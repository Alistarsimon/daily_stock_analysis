"""
妙想(MiaoXiang)金融数据源 — 东方财富妙想 MCP（mx-ds-mcp）封装

定位：
    补齐公开行情接口不稳定时的垂直数据块（个股资金流 / 筹码分布），
    不参与日线 K 线主链路（`_DAILY_MARKET_FETCHER_SUPPORT` 中支持市场为空集）。

数据来源：
    妙想 MCP Server（StreamableHttp + JSON-RPC 2.0），自然语言查询返回结构化表格：
    URL:    https://mxapi.eastmoney.com/mxds/mcp
    Header: em_api_key: <MX_APIKEY>
    工具:   mx_ashare_finance_data，参数 {"query": "<自然语言查询>"}

启用条件：
    配置 MX_APIKEY 后由 DataFetcherManager 自动实例化。

变更说明：
    旧版 finskillshub REST 接口（mkapi2.dfcfs.com/.../claw/query，请求头 apikey）
    已不识别当前 Key（返回 status=114），本实现改为官方现行 MCP 协议。
"""

import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from .base import (
    BaseFetcher,
    DataFetchError,
    _is_etf_code,
    _is_non_cn_request,
    normalize_stock_code,
)
from .realtime_types import ChipDistribution

logger = logging.getLogger(__name__)

# 妙想 MCP Server 地址（StreamableHttp）
MX_MCP_URL = "https://mxapi.eastmoney.com/mxds/mcp"
# A 股数据工具名
MX_TOOL_NAME = "mx_ashare_finance_data"

# 查询结果缓存 TTL（秒）：同一股票的资金流/筹码短期内复用，降低配额消耗
MX_CACHE_TTL_SECONDS = 300.0
# 相邻请求最小间隔（秒）：对接口保持礼貌
MX_MIN_REQUEST_INTERVAL_SECONDS = 0.3


def _parse_number(text: Any) -> Optional[float]:
    """从 '13.91' / '13.91元' / '-1.5' / '-' 等文本中提取数值；无有效数字返回 None。"""
    if text is None:
        return None
    s = str(text).strip().replace(",", "")
    if s in ("", "-", "--"):
        return None
    m = re.search(r"(-?\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else None


def _parse_money_yuan(text: Any) -> Optional[float]:
    """把 '-93.64万元' / '1.2亿' / '5.3083亿元' 解析为元的浮点数。"""
    if text is None:
        return None
    s = str(text).strip().replace(",", "")
    if "%" in s or "％" in s:
        return None
    val = _parse_number(s)
    if val is None:
        return None
    if "亿" in s:
        val *= 1e8
    elif "万" in s:
        val *= 1e4
    return val


def _parse_ratio(text: Any) -> Optional[float]:
    """把 '83.24%' 解析为 0.8324；'0.83' 视为已是小数。"""
    val = _parse_number(text)
    if val is None:
        return None
    if "%" in str(text or ""):
        val = val / 100.0
    if val > 1.0:
        # 兜底：个别查询可能返回 83.24 但不带 % 号
        val = val / 100.0
    return val


def _clean_date(text: Any) -> str:
    """'2026-12-04(日)' / '2026-12-04 15:00' → '2026-12-04'。"""
    s = str(text or "").strip()
    s = re.sub(r"\(.*?\)", "", s)
    return s.split(" ")[0]


class MiaoxiangFetcher(BaseFetcher):
    """妙想金融数据源（资金流 / 筹码分布补充源，MCP 协议）"""

    name = "MiaoxiangFetcher"
    # 声明该补充源可服务的资金流市场；探测与预算分配据此判断
    capital_flow_markets = {"cn"}
    # 筹码/资金流查询共享同一把准入锁，避免并发重复消耗配额
    _request_lock = threading.Lock()

    def __init__(
        self,
        api_key: str = "",
        priority: int = 6,
        timeout: int = 10,
        base_url: str = MX_MCP_URL,
        cache_ttl: float = MX_CACHE_TTL_SECONDS,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.priority = int(priority)
        self.timeout = int(timeout)
        self.base_url = base_url.rstrip("/")
        self._cache_ttl = float(cache_ttl)
        self._cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self._cache_lock = threading.Lock()
        self._last_request_ts = 0.0
        self._req_id = 0

    def is_available_for_request(self, capability: str = "") -> bool:
        """保持该补充源不进入任何日线行情路由。"""
        return capability != "daily_data"

    # ------------------------------------------------------------------
    # MCP 客户端
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_json_text(raw: str) -> str:
        """兼容两种响应体：直接 JSON，或 SSE（text/event-stream，数据在 data: 行）。"""
        s = (raw or "").strip()
        if s.startswith("{"):
            return s
        data_lines: List[str] = []
        for line in s.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
        return "".join(data_lines) if data_lines else s

    def _post_mcp(self, tool_query: str) -> List[Dict[str, Any]]:
        """调用 mx_ashare_finance_data，返回内层 data（sheet 列表）。"""
        if not self._request_lock.acquire(blocking=False):
            raise DataFetchError("妙想 MCP 请求仍在执行，跳过本次补充查询")
        try:
            wait = MX_MIN_REQUEST_INTERVAL_SECONDS - (time.time() - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)
            self._req_id += 1
            payload = {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "tools/call",
                "params": {
                    "name": MX_TOOL_NAME,
                    "arguments": {"query": tool_query},
                },
            }
            try:
                response = requests.post(
                    self.base_url,
                    headers={
                        "em_api_key": self.api_key,
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                envelope = json.loads(self._extract_json_text(response.text))
            except (requests.RequestException, ValueError) as exc:
                raise DataFetchError(f"妙想 MCP 请求失败: {exc}") from exc
            finally:
                self._last_request_ts = time.time()
        finally:
            self._request_lock.release()

        # JSON-RPC 层错误
        if isinstance(envelope.get("error"), dict):
            raise DataFetchError(f"妙想 MCP 返回错误: {envelope['error']}"[:160])

        result = envelope.get("result") or {}
        if result.get("isError"):
            raise DataFetchError(f"妙想 MCP 工具调用失败: {str(result)[:120]}")

        # 取第一个 text 内容块，其 text 为内层 JSON 字符串
        inner_text = ""
        for block in result.get("content", []) or []:
            if isinstance(block, dict) and block.get("type") == "text":
                inner_text = str(block.get("text", ""))
                break
        if not inner_text:
            raise DataFetchError("妙想 MCP 未返回内容块")
        try:
            inner = json.loads(inner_text)
        except ValueError as exc:
            raise DataFetchError("妙想 MCP 内容块解析失败") from exc

        sheets = inner.get("data")
        if not isinstance(sheets, list) or not sheets:
            raise DataFetchError("妙想 MCP 未返回数据表格")
        return sheets

    def _query_series(
        self, cache_key: str, tool_query: str
    ) -> List[Dict[str, Any]]:
        """查询并归一化为序列：[{'sheet','label','points':[(date, raw_value)...]}]，带 TTL 缓存。"""
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached and (time.time() - cached[0]) < self._cache_ttl:
                return cached[1]

        sheets = self._post_mcp(tool_query)
        series: List[Dict[str, Any]] = []
        for sheet in sheets:
            columns = sheet.get("columns") or []
            if len(columns) < 2:
                continue
            dates = [_clean_date(c) for c in columns[1:]]
            for item in sheet.get("items") or []:
                if not isinstance(item, list) or not item:
                    continue
                label = str(item[0]).strip()
                values = item[1:]
                points: List[Tuple[str, Any]] = []
                for idx, date in enumerate(dates):
                    raw = values[idx] if idx < len(values) else None
                    points.append((date, raw))
                series.append(
                    {
                        "sheet": str(sheet.get("sheetName", "")),
                        "label": label,
                        "points": points,
                    }
                )

        with self._cache_lock:
            self._cache[cache_key] = (time.time(), series)
        return series

    @staticmethod
    def _find_series(series: List[Dict[str, Any]], keyword: str) -> Optional[Dict[str, Any]]:
        """按指标名关键词查找序列，命中多个时返回第一个。"""
        for item in series:
            if keyword in item["label"]:
                return item
        return None

    # ------------------------------------------------------------------
    # 筹码分布
    # ------------------------------------------------------------------

    def get_chip_distribution(self, stock_code: str) -> Optional[ChipDistribution]:
        """
        通过妙想 MCP 获取筹码分布核心指标：
        平均成本（必填）/ 获利比例 / 90%集中度 / 70%集中度（可选）。

        Returns:
            ChipDistribution（source=miaoxiang），失败抛 DataFetchError。
        """
        stock_code = normalize_stock_code(stock_code)
        if _is_non_cn_request(stock_code) or _is_etf_code(stock_code):
            logger.debug(f"[API Skip] {stock_code} is not an A-share stock, no chip distribution data")
            return None

        series = self._query_series(
            f"chip:{stock_code}",
            f"{stock_code} 获利比例 平均成本 90%筹码集中度 70%筹码集中度",
        )

        cost_series = self._find_series(series, "平均成本")
        if cost_series is None or not cost_series["points"]:
            raise DataFetchError("妙想 MCP 筹码分布缺少平均成本")
        # 列日期为倒序（最新在前），取第一个点
        latest_date, latest_raw = cost_series["points"][0]
        avg_cost = _parse_number(latest_raw)
        if avg_cost is None or avg_cost <= 0:
            raise DataFetchError(f"妙想 MCP 平均成本无效: {latest_raw}")

        chip = ChipDistribution(
            code=stock_code,
            date=latest_date,
            source="miaoxiang",
        )
        chip.avg_cost = float(avg_cost)

        profit_item = self._find_series(series, "获利比例")
        if profit_item is not None:
            val = _parse_ratio(profit_item["points"][0][1])
            if val is not None:
                chip.profit_ratio = float(val)

        c90 = self._find_series(series, "90%筹码集中度")
        if c90 is None:
            c90 = self._find_series(series, "90%")
        if c90 is not None:
            val = _parse_ratio(c90["points"][0][1])
            if val is not None:
                chip.concentration_90 = float(val)

        c70 = self._find_series(series, "70%筹码集中度")
        if c70 is None:
            c70 = self._find_series(series, "70%")
        if c70 is not None:
            val = _parse_ratio(c70["points"][0][1])
            if val is not None:
                chip.concentration_70 = float(val)

        return chip

    # ------------------------------------------------------------------
    # 个股资金流
    # ------------------------------------------------------------------

    def get_capital_flow(self, stock_code: str, top_n: int = 5) -> Dict[str, Any]:
        """
        通过妙想 MCP 获取个股主力资金流：
        今日主力净流入 + 近5日/近10日主力净流入合计。

        Returns:
            与 AkshareFundamentalAdapter.get_capital_flow 同构的 payload。
        """
        result: Dict[str, Any] = {
            "status": "not_supported",
            "stock_flow": {},
            "sector_rankings": {"top": [], "bottom": []},
            "source_chain": [],
            "errors": [],
        }
        stock_code = normalize_stock_code(stock_code)
        if _is_non_cn_request(stock_code) or _is_etf_code(stock_code):
            return result

        try:
            series = self._query_series(
                f"flow:{stock_code}",
                f"{stock_code} 近10日每日主力净流入资金",
            )
        except DataFetchError as exc:
            result["errors"].append(f"miaoxiang: {exc}")
            return result

        # 精确选择金额列：排除“主力净流入占比/比例”，避免把百分比误当作资金额
        candidates = [item for item in series if "主力净流入" in item["label"]]
        flow_item = next(
            (
                item
                for item in candidates
                if "占比" not in item["label"] and "比例" not in item["label"]
            ),
            candidates[0] if candidates else None,
        )
        if flow_item is None:
            result["errors"].append("miaoxiang: no capital flow table")
            return result

        # 解析为 (date, 元) 序列，缺失值保留 None；按日期倒序（最新在前）
        parsed: List[Tuple[str, Optional[float]]] = [
            (date, _parse_money_yuan(raw)) for date, raw in flow_item["points"]
        ]
        parsed.sort(key=lambda x: x[0], reverse=True)

        if not parsed or all(v is None for _, v in parsed):
            result["errors"].append("miaoxiang: empty capital flow series")
            return result

        latest = parsed[0][1]

        # 窗口字段必须拿到完整交易日数据才输出，避免把部分历史合计误标为 5/10 日
        def window_sum(size: int) -> Optional[float]:
            window = parsed[:size]
            if len(window) < size or any(v is None for _, v in window):
                return None
            return sum(v for _, v in window)

        result["stock_flow"] = {
            "main_net_inflow": latest,
            "inflow_5d": window_sum(5),
            "inflow_10d": window_sum(10),
        }
        result["status"] = "partial"
        result["source_chain"].append("miaoxiang:capital_flow")
        return result

    # ------------------------------------------------------------------
    # 日线主链路：显式不支持（快速失败，避免占用降级链时间）
    # ------------------------------------------------------------------

    def _fetch_raw_data(self, stock_code: str, start_date: str, end_date: str):
        raise DataFetchError("MiaoxiangFetcher 不提供日线行情数据（专用补充数据源）")

    def _normalize_data(self, df: Any, stock_code: str):
        raise DataFetchError("MiaoxiangFetcher 不提供日线行情数据（专用补充数据源）")

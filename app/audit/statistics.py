"""检测量统计与系统概览（F9）。"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from app.db.connection import Database, get_database, now_db_time, utc_now


class StatisticsService:
    """聚合检测记录、图片、报告与审计数据，为后端概览提供统计结果。"""

    def __init__(self, db: Database | None = None, *, low_confidence_threshold: float | None = None) -> None:
        self.db = db or get_database()
        if low_confidence_threshold is None:
            try:
                from app.config import get_settings

                low_confidence_threshold = float(get_settings().get("detection.confidence_threshold"))
            except Exception:
                low_confidence_threshold = 0.85
        self.low_confidence_threshold = float(low_confidence_threshold)

    def overview(self) -> dict[str, Any]:
        """返回全局概览指标。"""
        total_detections = int(self.db.scalar("SELECT COUNT(*) FROM detection", (), 0))
        real_count = int(self.db.scalar("SELECT COUNT(*) FROM detection WHERE verdict = 'real'", (), 0))
        forged_count = total_detections - real_count
        avg_confidence = float(self.db.scalar("SELECT AVG(confidence) FROM detection", (), 0.0) or 0.0)
        low_confidence = int(
            self.db.scalar(
                "SELECT COUNT(*) FROM detection WHERE confidence < ?",
                (self.low_confidence_threshold,),
                0,
            )
        )
        reviewed = int(self.db.scalar("SELECT COUNT(*) FROM review", (), 0))
        pending_review = int(
            self.db.scalar(
                """
                SELECT COUNT(*)
                  FROM detection d
                  LEFT JOIN review r ON r.detection_id = d.detection_id
                 WHERE d.confidence < ? AND r.review_id IS NULL
                """,
                (self.low_confidence_threshold,),
                0,
            )
        )
        today = utc_now().strftime("%Y-%m-%d")
        today_count = int(
            self.db.scalar(
                "SELECT COUNT(*) FROM detection WHERE substr(created_at, 1, 10) = ?",
                (today,),
                0,
            )
        )
        return {
            "generated_at": now_db_time(),
            "images": int(self.db.scalar("SELECT COUNT(*) FROM image", (), 0)),
            "detections": total_detections,
            "real": real_count,
            "forged": forged_count,
            "forged_ratio": round(forged_count / total_detections, 4) if total_detections else 0.0,
            "avg_confidence": round(avg_confidence, 4),
            "low_confidence": low_confidence,
            "reviewed": reviewed,
            "pending_review": pending_review,
            "today_detections": today_count,
            "reports": int(self.db.scalar("SELECT COUNT(*) FROM report", (), 0)),
            "audit_logs": int(self.db.scalar("SELECT COUNT(*) FROM audit", (), 0)),
            "users": int(self.db.scalar("SELECT COUNT(*) FROM user", (), 0)),
            "active_sessions": int(
                self.db.scalar(
                    "SELECT COUNT(*) FROM session WHERE revoked_at IS NULL AND expires_at > ?",
                    (now_db_time(),),
                    0,
                )
            ),
            "low_confidence_threshold": self.low_confidence_threshold,
        }

    def verdict_distribution(self) -> dict[str, int]:
        rows = self.db.query_all("SELECT verdict, COUNT(*) AS total FROM detection GROUP BY verdict")
        result = {"real": 0, "forged": 0}
        for row in rows:
            result[str(row["verdict"])] = int(row["total"])
        return result

    def model_distribution(self) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            """
            SELECT model_version, COUNT(*) AS total,
                   SUM(CASE WHEN verdict = 'forged' THEN 1 ELSE 0 END) AS forged,
                   AVG(confidence) AS avg_confidence
              FROM detection
             GROUP BY model_version
             ORDER BY total DESC
            """
        )
        return [
            {
                "model_version": row["model_version"],
                "total": int(row["total"]),
                "forged": int(row["forged"] or 0),
                "avg_confidence": round(float(row["avg_confidence"] or 0.0), 4),
            }
            for row in rows
        ]

    def daily_detection_counts(self, days: int = 7) -> list[dict[str, Any]]:
        """返回最近 days 天（含今天）的逐日检测统计，缺失日期补零。"""
        days = max(1, min(int(days), 90))
        today = utc_now().date()
        start_date = today - timedelta(days=days - 1)
        rows = self.db.query_all(
            """
            SELECT substr(created_at, 1, 10) AS day,
                   COUNT(*) AS total,
                   SUM(CASE WHEN verdict = 'real' THEN 1 ELSE 0 END) AS real,
                   SUM(CASE WHEN verdict = 'forged' THEN 1 ELSE 0 END) AS forged
              FROM detection
             WHERE substr(created_at, 1, 10) >= ?
             GROUP BY day
            """,
            (start_date.strftime("%Y-%m-%d"),),
        )
        by_day = {row["day"]: row for row in rows}
        series: list[dict[str, Any]] = []
        for offset in range(days):
            day = (start_date + timedelta(days=offset)).strftime("%Y-%m-%d")
            row = by_day.get(day)
            series.append(
                {
                    "date": day,
                    "total": int(row["total"]) if row else 0,
                    "real": int(row["real"] or 0) if row else 0,
                    "forged": int(row["forged"] or 0) if row else 0,
                }
            )
        return series

    def confidence_histogram(self, bins: int = 10) -> dict[str, Any]:
        """按置信度区间统计检测记录数量。"""
        bins = max(2, min(int(bins), 20))
        rows = self.db.query_all("SELECT confidence FROM detection")
        counts = [0] * bins
        for row in rows:
            value = min(max(float(row["confidence"]), 0.0), 1.0)
            index = min(int(value * bins), bins - 1)
            counts[index] += 1
        edges = [round(i / bins, 4) for i in range(bins + 1)]
        return {"edges": edges, "counts": counts, "total": len(rows)}

    def audit_summary(self, days: int = 7) -> list[dict[str, Any]]:
        """按动作统计最近一段时间审计日志数量。"""
        cutoff = (utc_now() - timedelta(days=max(1, int(days)))).strftime("%Y-%m-%d %H:%M:%S")
        rows = self.db.query_all(
            """
            SELECT action, COUNT(*) AS total,
                   SUM(CASE WHEN result = 'failure' THEN 1 ELSE 0 END) AS failures
              FROM audit
             WHERE created_at >= ?
             GROUP BY action
             ORDER BY total DESC
            """,
            (cutoff,),
        )
        return [
            {"action": row["action"], "total": int(row["total"]), "failures": int(row["failures"] or 0)}
            for row in rows
        ]

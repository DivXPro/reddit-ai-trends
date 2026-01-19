"""
DuckDB Client Module

Provides a MongoDBClient-like interface backed by DuckDB for storing and
retrieving Reddit data.
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional

import duckdb
from dotenv import load_dotenv

from config import REPORT_CONFIG


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class DuckDBClient:
    """Client for interacting with DuckDB."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        default_name = REPORT_CONFIG["database_name"]
        self.db_path = db_path or os.getenv("DUCKDB_PATH", f"{default_name}.duckdb")
        self.conn = duckdb.connect(self.db_path)
        self._initialize_schema()
        logger.info("Connected to DuckDB database at %s", self.db_path)

    def _initialize_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS posts (
                post_id TEXT PRIMARY KEY,
                subreddit TEXT,
                created_utc TIMESTAMP,
                data JSON
            )
            """
        )

        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                report_id TEXT,
                timestamp TIMESTAMP,
                created_at TIMESTAMP,
                data JSON
            )
            """
        )

        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_posts_subreddit_created ON posts(subreddit, created_utc)"
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_reports_timestamp ON reports(timestamp)"
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_reports_created_at ON reports(created_at)"
        )

    def _json_dumps(self, value: Any) -> str:
        def default(obj: Any) -> Any:
            if isinstance(obj, datetime):
                return obj.isoformat()
            raise TypeError(f"Type {type(obj)} not serializable")

        return json.dumps(value, default=default)

    def _load_row(self, row: Optional[tuple]) -> Optional[Dict[str, Any]]:
        if not row:
            return None
        return json.loads(row[0])

    def _normalize_created_utc(self, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value)
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return datetime.utcnow()
        return datetime.utcnow()

    def _merge_comments(
        self,
        existing_comments: List[Dict[str, Any]],
        new_comments: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not existing_comments:
            now = datetime.utcnow()
            for comment in new_comments:
                comment["first_seen"] = now
                comment["last_updated"] = now
                comment["score_history"] = [
                    {"timestamp": now, "score": comment.get("score", 0)}
                ]
            return new_comments

        if not new_comments:
            return existing_comments

        existing_by_id = {
            c["comment_id"]: c for c in existing_comments if "comment_id" in c
        }

        merged: List[Dict[str, Any]] = []
        now = datetime.utcnow()
        new_comment_ids = set()

        for new_comment in new_comments:
            comment_id = new_comment.get("comment_id")
            if not comment_id:
                logger.warning("Comment missing comment_id, skipping")
                continue

            new_comment_ids.add(comment_id)

            if comment_id in existing_by_id:
                old_comment = existing_by_id[comment_id].copy()

                if "score_history" not in old_comment:
                    old_comment["score_history"] = []

                new_score = new_comment.get("score", 0)
                old_score = old_comment.get("score", 0)

                if new_score != old_score:
                    old_comment["score_history"].append(
                        {"timestamp": now, "score": new_score}
                    )

                    if len(old_comment["score_history"]) > 10:
                        old_comment["score_history"] = old_comment["score_history"][-10:]

                old_comment["score"] = new_score
                old_comment["body"] = new_comment.get(
                    "body", old_comment.get("body", "")
                )
                old_comment["last_updated"] = now
                old_comment.pop("historical", None)

                merged.append(old_comment)
            else:
                new_comment["first_seen"] = now
                new_comment["last_updated"] = now
                new_comment["score_history"] = [
                    {"timestamp": now, "score": new_comment.get("score", 0)}
                ]
                merged.append(new_comment)

        for comment_id, old_comment in existing_by_id.items():
            if comment_id not in new_comment_ids and not old_comment.get(
                "historical", False
            ):
                old_comment["historical"] = True
                old_comment["dropped_from_top"] = now
                merged.append(old_comment)

        merged.sort(key=lambda c: (c.get("historical", False), -c.get("score", 0)))

        current_comments = [c for c in merged if not c.get("historical", False)]
        historical_comments = [c for c in merged if c.get("historical", False)][:10]

        return current_comments + historical_comments

    def insert_or_update_posts(self, posts: List[Dict[str, Any]]) -> Dict[str, int]:
        if not posts:
            return {"inserted": 0, "updated": 0}

        inserted = 0
        updated = 0

        with self.conn:
            for post in posts:
                post_id = post["post_id"]
                existing_row = self.conn.execute(
                    "SELECT data FROM posts WHERE post_id = ?", [post_id]
                ).fetchone()

                existing_post = self._load_row(existing_row)

                post["last_updated"] = datetime.utcnow()

                if existing_post:
                    if "historical_metrics" not in post:
                        post["historical_metrics"] = []

                    if "historical_metrics" in existing_post:
                        post["historical_metrics"] = existing_post["historical_metrics"]

                    historical_entry = {
                        "timestamp": datetime.utcnow(),
                        "score": existing_post.get("score", 0),
                        "num_comments": existing_post.get("num_comments", 0),
                    }
                    post["historical_metrics"].append(historical_entry)

                    if len(post["historical_metrics"]) > 10:
                        post["historical_metrics"] = post["historical_metrics"][-10:]

                    if "photo_parse" in existing_post:
                        post["photo_parse"] = existing_post["photo_parse"]
                    if "youtube_transcript_summary" in existing_post:
                        post["youtube_transcript_summary"] = existing_post[
                            "youtube_transcript_summary"
                        ]
                    if "web_content_summary" in existing_post:
                        post["web_content_summary"] = existing_post[
                            "web_content_summary"
                        ]

                    existing_comments = existing_post.get("comments", [])
                    new_comments = post.get("comments", [])

                    if new_comments:
                        post["comments"] = self._merge_comments(
                            existing_comments, new_comments
                        )
                        post["comments_last_fetched"] = datetime.utcnow()
                    elif existing_comments:
                        post["comments"] = existing_comments
                        if "comments_last_fetched" in existing_post:
                            post["comments_last_fetched"] = existing_post[
                                "comments_last_fetched"
                            ]

                    updated += 1
                else:
                    inserted += 1

                created_utc = self._normalize_created_utc(post.get("created_utc"))
                subreddit = post.get("subreddit", "")
                data_json = self._json_dumps(post)

                if existing_post:
                    self.conn.execute(
                        """
                        UPDATE posts
                        SET subreddit = ?, created_utc = ?, data = ?
                        WHERE post_id = ?
                        """,
                        [subreddit, created_utc, data_json, post_id],
                    )
                else:
                    self.conn.execute(
                        """
                        INSERT INTO posts (post_id, subreddit, created_utc, data)
                        VALUES (?, ?, ?, ?)
                        """,
                        [post_id, subreddit, created_utc, data_json],
                    )

        return {"inserted": inserted, "updated": updated}

    def get_posts_by_subreddit(
        self, subreddit: str, limit: int = 100
    ) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT data
            FROM posts
            WHERE subreddit = ?
            ORDER BY created_utc DESC
            LIMIT ?
            """,
            [subreddit, limit],
        ).fetchall()

        return [json.loads(row[0]) for row in rows]

    def get_posts_by_time_range(
        self,
        start_time: datetime,
        end_time: datetime,
        subreddit: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        params: List[Any] = [start_time, end_time]
        if subreddit:
            query = """
                SELECT data
                FROM posts
                WHERE created_utc BETWEEN ? AND ? AND subreddit = ?
                ORDER BY created_utc DESC
            """
            params.append(subreddit)
        else:
            query = """
                SELECT data
                FROM posts
                WHERE created_utc BETWEEN ? AND ?
                ORDER BY created_utc DESC
            """

        rows = self.conn.execute(query, params).fetchall()
        return [json.loads(row[0]) for row in rows]

    def get_post_by_id(self, post_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT data FROM posts WHERE post_id = ? LIMIT 1", [post_id]
        ).fetchone()
        return self._load_row(row)

    def get_post_metrics_history(self, post_id: str) -> List[Dict[str, Any]]:
        post = self.get_post_by_id(post_id)
        if post and "historical_metrics" in post:
            return post["historical_metrics"]
        return []

    def insert_report(self, report: Dict[str, Any]) -> str:
        if "timestamp" not in report:
            report["timestamp"] = datetime.utcnow()
        if "created_at" not in report:
            report["created_at"] = report["timestamp"]

        report_id = report.get("report_id")
        if not report_id:
            report_id = f"report_{report['timestamp'].strftime('%Y%m%d_%H%M%S')}"
            report["report_id"] = report_id

        data_json = self._json_dumps(report)

        row = self.conn.execute(
            """
            INSERT INTO reports (report_id, timestamp, created_at, data)
            VALUES (?, ?, ?, ?)
            RETURNING id
            """,
            [report_id, report["timestamp"], report["created_at"], data_json],
        ).fetchone()

        return str(row[0])

    def get_latest_report(self) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            """
            SELECT data
            FROM reports
            ORDER BY timestamp DESC
            LIMIT 1
            """
        ).fetchone()
        return self._load_row(row)

    def get_reports_by_time_range(
        self, start_time: datetime, end_time: datetime
    ) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT data
            FROM reports
            WHERE timestamp BETWEEN ? AND ?
            ORDER BY timestamp DESC
            """,
            [start_time, end_time],
        ).fetchall()

        return [json.loads(row[0]) for row in rows]

    def close(self) -> None:
        if self.conn:
            self.conn.close()
            logger.info("DuckDB connection closed")

    def get_posts_by_date_range(
        self, start_date: datetime, end_date: datetime, limit: int = 100
    ) -> List[Dict[str, Any]]:
        start_timestamp = start_date
        end_timestamp = end_date

        rows = self.conn.execute(
            """
            SELECT data
            FROM posts
            WHERE created_utc BETWEEN ? AND ?
            ORDER BY created_utc ASC
            LIMIT ?
            """,
            [start_timestamp, end_timestamp, limit],
        ).fetchall()

        posts = [json.loads(row[0]) for row in rows]
        logger.info("Fetched %d posts from DuckDB by date range", len(posts))
        return posts

    def get_latest_posts(self, limit: int = 100) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT data
            FROM posts
            ORDER BY created_utc DESC
            LIMIT ?
            """,
            [limit],
        ).fetchall()

        posts = [json.loads(row[0]) for row in rows]
        logger.info("Fetched %d latest posts from DuckDB", len(posts))
        return posts

    def get_latest_report_before_date(
        self, date: datetime
    ) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            """
            SELECT data
            FROM reports
            WHERE created_at < ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            [date],
        ).fetchone()

        report = self._load_row(row)
        if report:
            logger.info(
                "Found latest report before %s with report_id: %s",
                date.isoformat(),
                report.get("report_id"),
            )
        else:
            logger.info("No report found before %s", date.isoformat())
        return report

    def save_report(
        self,
        reports: Dict[str, Any],
        posts: List[Dict[str, Any]],
        weekly_posts: List[Dict[str, Any]],
        monthly_posts: List[Dict[str, Any]],
    ) -> str:
        try:
            report_data = {
                "report_id": f"report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
                "timestamp": datetime.utcnow(),
                "created_at": datetime.utcnow(),
                "reports": reports,
                "posts_data": posts,
                "weekly_posts": weekly_posts,
                "monthly_posts": monthly_posts,
            }

            report_id = self.insert_report(report_data)
            logger.info("Saved report data to DuckDB with ID: %s", report_id)
            return report_id
        except Exception as e:
            logger.error("Failed to save report data to DuckDB: %s", e)
            raise


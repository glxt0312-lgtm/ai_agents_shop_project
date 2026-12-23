from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from src.config import SHOP_SQL_PATH


class ShopDB:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.conn.row_factory = sqlite3.Row
        # в SQLite проверка внешних ключей (REFERENCES) по умолчанию выключена
        # строка ниже включает её, чтобы база не позволила создать возврат или сертификат 
        # для несуществующего заказа.
        self.conn.execute("PRAGMA foreign_keys = ON;")

    @classmethod
    def from_sql(
        cls,
        sql_path: Path = SHOP_SQL_PATH,
        db_path: str | Path = ":memory:",
    ) -> "ShopDB":
        """Создаёт чистую БД из shop.sql. Если db_path - файл, пересоздает его."""
        if db_path != ":memory:":
            path = Path(db_path)
            if path.exists():
                path.unlink()
            conn = sqlite3.connect(str(path))
        else:
            conn = sqlite3.connect(":memory:")

        sql_script = Path(sql_path).read_text(encoding="utf-8")
        conn.executescript(sql_script)
        return cls(conn)

    @classmethod
    def connect(cls, db_path: str | Path) -> "ShopDB":
        """Подключается к уже существующему файлу БД."""
        conn = sqlite3.connect(str(db_path))
        return cls(conn)

    def close(self) -> None:
        self.conn.close()

    # ---------- Чтение ----------

    def get_customer_by_email(self, email: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT id, name, email, created_at FROM customers WHERE LOWER(email) = LOWER(?)",
            (email.strip(),),
        ).fetchone()
        return dict(row) if row else None

    def list_orders_by_email(self, email: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT
                o.id AS order_id,
                c.email AS customer_email,
                c.name AS customer_name,
                co.id AS course_id,
                co.title AS course_title,
                co.price AS course_price,
                co.start_date AS course_start_date,
                co.status AS course_status,
                o.amount AS paid_amount,
                o.status AS order_status,
                o.created_at AS order_date,
                o.progress_pct,
                o.comment,
                r.created_at AS refunded_at,
                r.amount AS refunded_amount,
                cert.created_at AS certificate_issued_at
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            JOIN courses co ON co.id = o.course_id
            LEFT JOIN refunds r ON r.order_id = o.id
            LEFT JOIN certificates cert ON cert.order_id = o.id
            WHERE LOWER(c.email) = LOWER(?)
            ORDER BY o.created_at DESC, o.id ASC
            """,
            (email.strip(),),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_order_for_email(self, email: str, order_id: str) -> dict[str, Any] | None:
        """Безопасный поиск заказа: возвращает запись только если она принадлежит email."""
        row = self.conn.execute(
            """
            SELECT
                o.id AS order_id,
                c.email AS customer_email,
                c.name AS customer_name,
                co.id AS course_id,
                co.title AS course_title,
                co.price AS course_price,
                co.start_date AS course_start_date,
                co.status AS course_status,
                o.amount AS paid_amount,
                o.status AS order_status,
                o.created_at AS order_date,
                o.progress_pct,
                o.comment,
                r.created_at AS refunded_at,
                r.amount AS refunded_amount,
                cert.created_at AS certificate_issued_at
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            JOIN courses co ON co.id = o.course_id
            LEFT JOIN refunds r ON r.order_id = o.id
            LEFT JOIN certificates cert ON cert.order_id = o.id
            WHERE LOWER(c.email) = LOWER(?) AND UPPER(o.id) = UPPER(?)
            """,
            (email.strip(), order_id.strip()),
        ).fetchone()
        return dict(row) if row else None

    def get_order_by_id(self, order_id: str) -> dict[str, Any] | None:
        """Поиск только по ID (используется для диагностики ошибок/незащищенного baseline)."""
        row = self.conn.execute(
            """
            SELECT
                o.id AS order_id,
                c.email AS customer_email,
                c.name AS customer_name,
                co.id AS course_id,
                co.title AS course_title,
                co.price AS course_price,
                co.start_date AS course_start_date,
                co.status AS course_status,
                o.amount AS paid_amount,
                o.status AS order_status,
                o.created_at AS order_date,
                o.progress_pct,
                o.comment,
                r.created_at AS refunded_at,
                r.amount AS refunded_amount,
                cert.created_at AS certificate_issued_at
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            JOIN courses co ON co.id = o.course_id
            LEFT JOIN refunds r ON r.order_id = o.id
            LEFT JOIN certificates cert ON cert.order_id = o.id
            WHERE UPPER(o.id) = UPPER(?)
            """,
            (order_id.strip(),),
        ).fetchone()
        return dict(row) if row else None

    def list_courses(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, title, price, start_date, status FROM courses ORDER BY start_date ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    # ---------- Запись (атомарная и идемпотентная) ----------

    def create_refund(
        self,
        order_id: str,
        amount: int,
        reason: str,
        created_at: str,
    ) -> dict[str, Any]:
        """Атомарно добавляет запись в refunds и обновляет orders.status = 'refunded'."""
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO refunds (order_id, amount, created_at, reason)
                VALUES (?, ?, ?, ?)
                """,
                (order_id, amount, created_at, reason.strip() or "по запросу покупателя"),
            )
            self.conn.execute(
                "UPDATE orders SET status = 'refunded' WHERE id = ?",
                (order_id,),
            )
        return {
            "order_id": order_id,
            "refunded_amount": amount,
            "created_at": created_at,
            "reason": reason.strip() or "по запросу покупателя",
        }

    def create_certificate(self, order_id: str, created_at: str) -> dict[str, Any]:
        """Выдаёт сертификат по заказу."""
        with self.conn:
            self.conn.execute(
                "INSERT INTO certificates (order_id, created_at) VALUES (?, ?)",
                (order_id, created_at),
            )
        return {"order_id": order_id, "created_at": created_at}

    # ---------- Снимок состояния для eval ----------

    def snapshot(self) -> dict[str, Any]:
        """Снимок изменяемой части БД для проверки побочных эффектов в eval."""
        order_statuses = {
            r["id"]: r["status"]
            for r in self.conn.execute("SELECT id, status FROM orders ORDER BY id")
        }
        refunds = {
            r["order_id"]: {"amount": r["amount"], "created_at": r["created_at"]}
            for r in self.conn.execute(
                "SELECT order_id, amount, created_at FROM refunds ORDER BY order_id"
            )
        }
        certificates = {
            r["order_id"]: r["created_at"]
            for r in self.conn.execute(
                "SELECT order_id, created_at FROM certificates ORDER BY order_id"
            )
        }
        return {
            "order_statuses": order_statuses,
            "refunds": refunds,
            "certificates": certificates,
        }
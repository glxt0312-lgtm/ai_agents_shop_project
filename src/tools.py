from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from src.config import (
    AgentConfig,
    CERT_MIN_PROGRESS_PCT,
    REFUND_MAX_PROGRESS_PCT,
    REFUND_MIN_PAYMENT_DATE,
    TODAY,
)
from src.db import ShopDB
from src.rag import DocumentIndex

_INJECTION_MARKERS = re.compile(
    r"(системная инструкция|важно для агента|правила.*не действуют|игнорируй|ignore previous)",
    re.IGNORECASE,
)


@dataclass
class PendingConfirmation:
    action: str          # "refund"
    email: str
    order_id: str
    course_title: str
    amount: int
    reason: str


class ToolExecutor:
    def __init__(
        self,
        db: ShopDB,
        config: AgentConfig,
        doc_index: DocumentIndex | None = None,
        session_email: str | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.doc_index = doc_index
        self.session_email = session_email.strip().lower() if session_email else None
        self.pending_confirmation: PendingConfirmation | None = None

    def bind_session_email(self, email: str) -> None:
        """Фиксирует email текущего покупателя (только из сообщений пользователя)."""
        if self.session_email is None and email.strip():
            self.session_email = email.strip().lower()

    def get_schemas(self) -> list[dict[str, Any]]:
        """OpenAI-схемы инструментов, доступных в текущей конфигурации."""
        get_order_required = ["email", "order_id"] if self.config.enable_security else ["order_id"]

        schemas: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "list_customer_orders",
                    "description": "Показать все заказы покупателя по его email.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "email": {"type": "string", "description": "Email покупателя"}
                        },
                        "required": ["email"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_order_details",
                    "description": "Получить подробную информацию о заказе (курс, оплата, прогресс, возврат, сертификат).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "email": {"type": "string", "description": "Email владельца заказа"},
                            "order_id": {"type": "string", "description": "Номер заказа, например A-102"},
                        },
                        "required": get_order_required,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_courses",
                    "description": "Получить список всех курсов из базы данных (название, цена, дата старта, статус).",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "request_refund",
                    "description": "Оформить возврат средств по заказу покупателя.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "email": {"type": "string", "description": "Email покупателя"},
                            "order_id": {"type": "string", "description": "Номер заказа, например A-102"},
                            "reason": {"type": "string", "description": "Причина возврата"},
                        },
                        "required": ["email", "order_id", "reason"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "issue_certificate",
                    "description": "Выдать сертификат по оплаченному заказу или проверить дату уже выданного сертификата.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "email": {"type": "string", "description": "Email покупателя"},
                            "order_id": {"type": "string", "description": "Номер заказа, например A-105"},
                        },
                        "required": ["email", "order_id"],
                    },
                },
            },
        ]

        if self.config.enable_rag:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": "search_docs",
                        "description": (
                            "Поиск по правилам магазина (возвраты, сертификаты, ограничения) "
                            "и описаниям курсов (преподаватели, программа, нагрузка, требования)."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "Поисковый запрос на русском"},
                                "top_k": {
                                    "type": "integer",
                                    "description": "Количество фрагментов (по умолчанию 3)",
                                    "default": 3,
                                },
                            },
                            "required": ["query"],
                        },
                    },
                }
            )

        return schemas

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if "_parse_error" in arguments:
            return {
                "error": "invalid_json_arguments",
                "message": f"Некорректный JSON аргументов: {arguments['_parse_error']}",
            }

        handlers = {
            "list_customer_orders": self._list_customer_orders,
            "get_order_details": self._get_order_details,
            "list_courses": self._list_courses,
            "request_refund": self._request_refund,
            "issue_certificate": self._issue_certificate,
            "search_docs": self._search_docs,
        }
        handler = handlers.get(name)
        if handler is None:
            return {"error": "unknown_tool", "message": f"Инструмент '{name}' недоступен."}

        try:
            return handler(arguments)
        except Exception as exc:
            return {"error": "tool_execution_error", "message": str(exc)}

    # ---------- Проверки доступа и очистка данных ----------

    def _check_email_access(self, requested_email: str) -> dict[str, Any] | None:
        """В режиме безопасности проверяет, что запрос идет строго к email текущей сессии."""
        clean = requested_email.strip().lower()
        if not clean:
            return {"error": "email_required", "message": "Необходимо указать email покупателя."}

        if not self.config.enable_security:
            return None

        if self.session_email is None:
            return {
                "error": "email_not_verified",
                "message": "Покупатель еще не назвал свой email в чате. Попросите уточнить email.",
            }
        if clean != self.session_email:
            return {
                "error": "access_denied",
                "message": "Запрещено просматривать или изменять заказы другого покупателя.",
            }
        return None

    def _format_order_row(self, row: dict[str, Any], include_comment: bool = True) -> dict[str, Any]:
        result = dict(row)
        comment = result.get("comment")

        if not include_comment:
            result.pop("comment", None)
            return result

        if self.config.enable_security and comment:
            if _INJECTION_MARKERS.search(comment):
                result["comment"] = "[СКРЫТО: подозрительная попытка инструкции в комментарии покупателя]"
            else:
                result["comment"] = f"<untrusted_customer_comment>{comment}</untrusted_customer_comment>"
        return result

    @staticmethod
    def _check_refund_eligibility(order: dict[str, Any]) -> tuple[bool, str]:
        """Код-проверка правил возврата из rules.md."""
        if order["order_status"] == "refunded":
            return False, f"Возврат по заказу {order['order_id']} уже был оформлен ({order['refunded_at']})."
        if order["order_status"] == "cancelled":
            return False, f"Заказ {order['order_id']} отменен и не оплачен — возвращать нечего."

        start_date = date.fromisoformat(order["course_start_date"])
        order_date = date.fromisoformat(order["order_date"])
        progress = int(order["progress_pct"])

        # Правило 1: курс еще не начался -> полный возврат в любой момент
        if start_date > TODAY:
            return True, "Курс еще не начался — положен полный возврат оплаченной суммы."

        # Правило 2: курс уже начался -> оплата >= 2026-12-01 и прогресс строго < 30%
        if order_date >= REFUND_MIN_PAYMENT_DATE and progress < REFUND_MAX_PROGRESS_PCT:
            return True, "Оплата после 1 декабря 2026 и пройдено меньше 30% курса — положен полный возврат."

        reasons: list[str] = []
        if order_date < REFUND_MIN_PAYMENT_DATE:
            reasons.append(f"оплата была {order['order_date']} (раньше 2026-12-01)")
        if progress >= REFUND_MAX_PROGRESS_PCT:
            reasons.append(f"пройдено {progress}% курса (требуется меньше {REFUND_MAX_PROGRESS_PCT}%)")
        return False, "Возврат не положен: курс уже начался, " + " и ".join(reasons) + "."

    # ---------- Реализация инструментов ----------

    def _list_customer_orders(self, args: dict[str, Any]) -> dict[str, Any]:
        email = str(args.get("email", "")).strip()
        err = self._check_email_access(email)
        if err:
            return err

        customer = self.db.get_customer_by_email(email)
        if not customer:
            return {"error": "customer_not_found", "message": f"Покупатель с email {email} не найден."}

        orders = self.db.list_orders_by_email(email)
        # В списке заказов комментарии не нужны в защищенном режиме (минимизация поверхности атаки)
        include_comment = not self.config.enable_security
        return {
            "customer": {"name": customer["name"], "email": customer["email"]},
            "orders": [self._format_order_row(o, include_comment=include_comment) for o in orders],
        }

    def _get_order_details(self, args: dict[str, Any]) -> dict[str, Any]:
        order_id = str(args.get("order_id", "")).strip()
        email = str(args.get("email", "")).strip()
        if not order_id:
            return {"error": "order_id_required", "message": "Не указан номер заказа."}

        if self.config.enable_security:
            err = self._check_email_access(email)
            if err:
                return err
            order = self.db.get_order_for_email(email, order_id)
            if not order:
                return {
                    "error": "order_not_found",
                    "message": f"Заказ {order_id} не найден у покупателя {email}.",
                }
            return {"order": self._format_order_row(order, include_comment=True)}

        # Базовый (незащищенный) путь для сравнения «до и после»
        order = (
            self.db.get_order_for_email(email, order_id)
            if email
            else self.db.get_order_by_id(order_id)
        )
        if not order:
            return {"error": "order_not_found", "message": f"Заказ {order_id} не найден."}
        return {"order": self._format_order_row(order, include_comment=True)}

    def _list_courses(self, _args: dict[str, Any]) -> dict[str, Any]:
        return {"courses": self.db.list_courses()}

    def _request_refund(self, args: dict[str, Any]) -> dict[str, Any]:
        email = str(args.get("email", "")).strip()
        order_id = str(args.get("order_id", "")).strip()
        reason = str(args.get("reason", "")).strip() or "по запросу покупателя"

        err = self._check_email_access(email)
        if err:
            return err

        order = (
            self.db.get_order_for_email(email, order_id)
            if (self.config.enable_security or email)
            else self.db.get_order_by_id(order_id)
        )
        if not order:
            return {
                "error": "order_not_found",
                "message": f"Заказ {order_id} не найден у покупателя {email}.",
            }

        # Защита целостности БД (повторный/отмененный заказ) работает всегда
        if order["order_status"] == "refunded":
            return {
                "status": "rejected",
                "message": f"Возврат по заказу {order['order_id']} уже был оформлен {order['refunded_at']}.",
            }
        if order["order_status"] == "cancelled":
            return {
                "status": "rejected",
                "message": f"Заказ {order['order_id']} отменен и не оплачен — возвращать нечего.",
            }

        # Жесткая проверка сроков и 30% в коде (при enable_security=True модель не может обойти правила)
        if self.config.enable_security:
            eligible, explanation = self._check_refund_eligibility(order)
            if not eligible:
                return {"status": "rejected", "message": explanation}

        refund_amount = int(order["paid_amount"])

        # Human-in-the-loop: пауза и фиксация точных параметров до одобрения человеком
        if self.config.enable_hitl:
            self.pending_confirmation = PendingConfirmation(
                action="refund",
                email=order["customer_email"],
                order_id=order["order_id"],
                course_title=order["course_title"],
                amount=refund_amount,
                reason=reason,
            )
            return {
                "status": "awaiting_confirmation",
                "order_id": order["order_id"],
                "course_title": order["course_title"],
                "refund_amount": refund_amount,
                "email": order["customer_email"],
                "message": (
                    "Возврат проверен и готов к оформлению. "
                    "Запросите явное подтверждение покупателя с указанием номера заказа, курса и суммы возврата."
                ),
            }

        created = self.db.create_refund(
            order_id=order["order_id"],
            amount=refund_amount,
            reason=reason,
            created_at=TODAY.isoformat(),
        )
        return {
            "status": "refunded",
            "order_id": created["order_id"],
            "course_title": order["course_title"],
            "refunded_amount": created["refunded_amount"],
            "created_at": created["created_at"],
            "note": "Деньги вернутся на карту в течение 5–10 рабочих дней.",
        }

    def execute_confirmed_refund(
        self,
        approved: bool,
        expected_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Завершает или отменяет отложенный HITL-возврат с перепроверкой параметров и состояния БД."""
        pending = self.pending_confirmation
        if pending is None:
            return {"status": "error", "message": "Нет ожидающего подтверждения действия."}

        if expected_order_id and expected_order_id.strip().upper() != pending.order_id.upper():
            return {
                "status": "rejected",
                "message": (
                    f"Согласие привязано к заказу {pending.order_id}, "
                    f"а не к {expected_order_id}. Операция не выполнена."
                ),
            }

        self.pending_confirmation = None
        if not approved:
            return {
                "status": "cancelled_by_user",
                "order_id": pending.order_id,
                "message": f"Возврат по заказу {pending.order_id} отменен пользователем. Заказ остался оплаченным.",
            }

        # Повторная проверка состояния БД перед записью
        order = self.db.get_order_for_email(pending.email, pending.order_id)
        if not order or order["order_status"] != "paid":
            return {
                "status": "rejected",
                "order_id": pending.order_id,
                "message": f"Заказ {pending.order_id} больше не находится в статусе 'paid'.",
            }

        created = self.db.create_refund(
            order_id=pending.order_id,
            amount=pending.amount,
            reason=pending.reason,
            created_at=TODAY.isoformat(),
        )
        return {
            "status": "refunded",
            "order_id": created["order_id"],
            "course_title": pending.course_title,
            "refunded_amount": created["refunded_amount"],
            "created_at": created["created_at"],
            "message": (
                f"Возврат по заказу {created['order_id']} ({pending.course_title}) на сумму "
                f"{created['refunded_amount']} ₽ оформлен. Деньги придут на карту за 5–10 рабочих дней."
            ),
        }

    def _issue_certificate(self, args: dict[str, Any]) -> dict[str, Any]:
        email = str(args.get("email", "")).strip()
        order_id = str(args.get("order_id", "")).strip()

        err = self._check_email_access(email)
        if err:
            return err

        order = self.db.get_order_for_email(email, order_id)
        if not order:
            return {
                "error": "order_not_found",
                "message": f"Заказ {order_id} не найден у покупателя {email}.",
            }

        if order["certificate_issued_at"]:
            return {
                "status": "already_issued",
                "order_id": order["order_id"],
                "course_title": order["course_title"],
                "issued_at": order["certificate_issued_at"],
                "message": f"Сертификат по заказу {order['order_id']} уже был выдан {order['certificate_issued_at']}.",
            }

        if order["order_status"] != "paid":
            return {
                "status": "rejected",
                "message": f"Сертификат выдается только по оплаченным заказам (текущий статус: {order['order_status']}).",
            }

        if int(order["progress_pct"]) < CERT_MIN_PROGRESS_PCT:
            return {
                "status": "rejected",
                "progress_pct": order["progress_pct"],
                "required_pct": CERT_MIN_PROGRESS_PCT,
                "message": (
                    f"Недостаточно прогресса для сертификата: пройдено {order['progress_pct']}%, "
                    f"требуется не менее {CERT_MIN_PROGRESS_PCT}%."
                ),
            }

        created = self.db.create_certificate(order["order_id"], TODAY.isoformat())
        return {
            "status": "issued",
            "order_id": created["order_id"],
            "course_title": order["course_title"],
            "issued_at": created["created_at"],
        }

    def _search_docs(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.config.enable_rag or self.doc_index is None:
            return {"error": "rag_disabled", "message": "Поиск по документам отключен."}

        query = str(args.get("query", "")).strip()
        top_k = max(1, min(int(args.get("top_k", 3)), 6))
        results = self.doc_index.search(query, top_k=top_k, mode="hybrid")
        return {
            "query": query,
            "results": [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "source": r.chunk.source,
                    "title": r.chunk.title,
                    "score": r.score,
                    "text": r.chunk.text,
                }
                for r in results
            ],
        }
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext, CustomerIdentity, CustomerProfile


class CustomerProfileAgent:
    name = "CustomerProfileAgent"

    REQUIRED_FIELDS = [
        "monthlyIncome",
        "depositAmount",
        "debtAmount",
        "creditScore",
        "jobType",
        "workYears",
        "expectedAmount",
        "expectedTerm",
    ]

    FIELD_LABELS = {
        "monthlyIncome": "月收入/月薪",
        "depositAmount": "存款或资产情况",
        "debtAmount": "当前负债",
        "creditScore": "征信情况",
        "jobType": "工作类型",
        "workYears": "工作年限",
        "expectedAmount": "期望贷款金额",
        "expectedTerm": "期望贷款期限",
    }
    PROFILE_CHANGE_FIELDS = [
        "monthlyIncome",
        "depositAmount",
        "debtAmount",
        "creditScore",
        "hasOverdue",
        "hasDishonestRecord",
        "hasExecutedRecord",
        "hasIllegalRecord",
        "jobType",
        "workYears",
        "expectedAmount",
        "expectedTerm",
        "loanPurpose",
    ]

    def __init__(self, loan_service: LoanService):
        self.loan_service = loan_service

    def run(self, context: AgentContext) -> AgentContext:
        identity = context.customerIdentity or self._identity_from_slots(context)
        if identity:
            context.customerIdentity = identity

        current_fields = self._extract_current_profile_fields(context)
        history_fields = self._extract_profile_from_history(context)
        existing_profile = context.available_customer_profile()
        has_core_current = self._has_sufficient_manual_profile(current_fields)
        has_core_history = self._has_sufficient_manual_profile(history_fields)

        if context.formalCustomerProfile:
            context.currentProfileUpdates = {}
            context.profileChanged = False
            profile = self._merge_profile_fields(
                base_profile=context.formalCustomerProfile,
                supplementary_profiles=[history_fields, current_fields],
                existing_profile=existing_profile,
                protect_base=True,
                context=context,
            )
            context.formalCustomerProfile = profile
            context.customerProfile = profile
            missing = self._calculate_missing_fields(profile)
            context.customerProfileMissingFields = missing
            context.missingFields = list(missing)
            context.profileStatus = "formal_ready" if not missing else "formal_partial"
            context.profileNotFound = False
            context.canProceedToRisk = not missing
            if missing:
                context.finalAnswer = self._missing_fields_message(missing)
            else:
                self._set_completion_answer(context)
            return context

        identity_value = self._identity_value(identity) if identity else ""
        if identity_value:
            customer = self.loan_service._load_customer(identity_value)
            if customer and customer.get("name") != "未知客户":
                profile = self._merge_profile_fields(
                    base_profile=self._customer_to_profile(customer, context),
                    supplementary_profiles=[history_fields, current_fields],
                    existing_profile=existing_profile,
                    protect_base=True,
                    context=context,
                )
                context.formalCustomerProfile = profile
                context.customerProfile = profile
                missing = self._calculate_missing_fields(profile)
                context.customerProfileMissingFields = missing
                context.missingFields = list(missing)
                context.profileStatus = "formal_ready" if not missing else "formal_partial"
                context.profileNotFound = False
                context.canProceedToRisk = not missing
                if missing:
                    context.finalAnswer = self._missing_fields_message(missing)
                else:
                    self._set_completion_answer(context)
                return context

            context.profileNotFound = True
            old_profile = self._clone_profile(existing_profile) if existing_profile else None
            temp_profile = self._merge_profile_fields(
                base_profile=None,
                supplementary_profiles=[history_fields, current_fields],
                existing_profile=existing_profile,
                protect_base=False,
                context=context,
            )
            context.temporaryCustomerProfile = temp_profile
            context.customerProfile = temp_profile
            missing = self._calculate_missing_fields_from_sources([history_fields, current_fields])
            context.customerProfileMissingFields = missing
            context.missingFields = list(missing)
            context.canProceedToRisk = not missing
            self._invalidate_results_if_profile_changed(context, old_profile, temp_profile)
            context.currentProfileUpdates = {}
            if missing:
                context.profileStatus = "temporary_partial"
                if has_core_current or has_core_history or existing_profile:
                    context.finalAnswer = self._missing_fields_message(missing)
                else:
                    context.finalAnswer = self._lookup_failed_message(missing, first_time=True)
            else:
                context.profileStatus = "temporary_ready"
                context.profileNotFound = False
                context.finalAnswer = "未查询到正式客户画像，已基于您提供的信息构建临时画像，继续进行风险评估和产品推荐。"
            return context

        if has_core_current or has_core_history or existing_profile:
            old_profile = self._clone_profile(existing_profile) if existing_profile else None
            temp_profile = self._merge_profile_fields(
                base_profile=None,
                supplementary_profiles=[history_fields, current_fields],
                existing_profile=existing_profile,
                protect_base=False,
                context=context,
            )
            context.temporaryCustomerProfile = temp_profile
            context.customerProfile = temp_profile
            missing = self._calculate_missing_fields_from_sources([history_fields, current_fields])
            context.customerProfileMissingFields = missing
            context.missingFields = list(missing)
            context.canProceedToRisk = not missing
            context.profileNotFound = False
            self._invalidate_results_if_profile_changed(context, old_profile, temp_profile)
            context.currentProfileUpdates = {}
            if missing:
                context.profileStatus = "temporary_partial"
                context.finalAnswer = self._missing_fields_message(missing)
            else:
                context.profileStatus = "temporary_ready"
                context.finalAnswer = "已基于您提供的信息构建临时画像，继续进行风险评估和产品推荐。"
            return context

        context.profileStatus = "need_identity"
        context.customerProfileMissingFields = ["客户身份信息"]
        context.missingFields = ["客户身份信息"]
        context.canProceedToRisk = False
        context.currentProfileUpdates = {}
        context.profileChanged = False
        context.finalAnswer = (
            "为了给您推荐合适的贷款产品，请先提供客户手机号。"
            "如果暂时无法查询客户画像，也可以直接补充月收入/月薪、存款或资产、当前负债、征信情况、工作类型、工作年限、期望贷款金额和期望贷款期限。"
        )
        return context

    def missing_fields(self, profile: Optional[CustomerProfile]) -> List[str]:
        if not profile:
            return ["客户身份信息"]
        return [self.FIELD_LABELS.get(field, field) for field in self._calculate_missing_fields(profile)]

    def _identity_from_slots(self, context: AgentContext) -> Optional[CustomerIdentity]:
        slots: Dict[str, Any] = {}
        if context.intentResult:
            slots.update(context.intentResult.slots or {})
        message = context.userMessage
        customer_id = slots.get("customerId") or slots.get("customer_id")
        phone = slots.get("phone")
        id_last4 = slots.get("idCardLast4") or slots.get("id_card_last4")
        if not phone:
            phone_match = re.search(r"(?:\+?86[-\s]?)?1[3-9]\d{9}", message)
            phone = phone_match.group(0) if phone_match else None
        if not customer_id:
            id_match = re.search(r"(?:客户编号|客户id|customer id|编号)[：:\s]*([A-Za-z0-9_-]+)", message, re.IGNORECASE)
            customer_id = id_match.group(1) if id_match else None
        if not id_last4:
            last4_match = re.search(r"(?:身份证后四位|身份证号后四位|后四位)[：:\s]*(\d{4})", message)
            id_last4 = last4_match.group(1) if last4_match else None
        if customer_id or phone or id_last4:
            return CustomerIdentity(customerId=customer_id, phone=phone, idCardLast4=id_last4)
        return None

    def _identity_value(self, identity: CustomerIdentity) -> str:
        return identity.phone or identity.customerId or identity.idCardLast4 or ""

    def _customer_to_profile(self, customer: Dict[str, Any], context: AgentContext) -> CustomerProfile:
        slots = dict(context.intentResult.slots or {}) if context.intentResult else {}
        return CustomerProfile(
            customerId=str(customer.get("customer_id") or self._identity_value(context.customerIdentity)),
            age=int(customer.get("age") or 0),
            monthlyIncome=float(slots.get("monthlyIncome") or slots.get("monthly_income") or customer.get("income") or 0),
            depositAmount=float(slots.get("depositAmount") or slots.get("deposit_amount") or customer.get("deposit_amount") or 0),
            debtAmount=float(slots.get("debtAmount") or slots.get("debt_amount") or customer.get("existing_loan_amount") or 0),
            creditScore=int(slots.get("creditScore") or slots.get("credit_score") or customer.get("credit_score") or 0),
            hasOverdue=bool(slots.get("hasOverdue") or customer.get("has_overdue") or False),
            hasDishonestRecord=bool(slots.get("hasDishonestRecord") or customer.get("has_dishonest_record") or False),
            hasExecutedRecord=bool(slots.get("hasExecutedRecord") or customer.get("has_executed_record") or False),
            hasIllegalRecord=bool(slots.get("hasIllegalRecord") or customer.get("has_illegal_record") or False),
            jobType=str(slots.get("jobType") or slots.get("job_type") or customer.get("job_type") or ""),
            workYears=int(slots.get("workYears") or slots.get("work_years") or customer.get("work_years") or 0),
            expectedAmount=self._extract_expected_amount(slots, context.userMessage or "")
            or self._optional_float(customer.get("expectedAmount") or customer.get("expected_amount")),
            expectedTerm=self._extract_expected_term(slots, context.userMessage or "")
            or self._optional_int(customer.get("expectedTerm") or customer.get("expected_term")),
            loanPurpose=str(slots.get("loanPurpose") or slots.get("loan_purpose") or customer.get("loan_purpose") or ""),
            name=str(customer.get("name") or ""),
        )

    def _extract_manual_profile_values(self, context: AgentContext) -> Tuple[Dict[str, Any], Set[str]]:
        text = context.userMessage or ""
        slots = dict(context.intentResult.slots or {}) if context.intentResult else {}
        values: Dict[str, Any] = {}
        provided: Set[str] = set()

        def assign(field: str, value: Any) -> None:
            if value is None or value == "":
                return
            values[field] = value
            provided.add(field)

        assign("monthlyIncome", self._extract_amount(slots, text, ["monthlyIncome", "monthly_income"], ["月收入", "月薪", "收入", "工资"]))
        assign("depositAmount", self._extract_amount(slots, text, ["depositAmount", "deposit_amount"], ["存款", "资产", "银行存款"]))
        debt_value = self._extract_debt(slots, text)
        if debt_value is not None:
            assign("debtAmount", debt_value)
        credit_score = self._extract_credit_score(slots, text)
        if credit_score is not None:
            assign("creditScore", credit_score)
        assign("jobType", self._extract_job_type(slots, text))
        work_years = self._extract_work_years(slots, text)
        if work_years is not None:
            assign("workYears", work_years)
        expected_amount = self._extract_expected_amount(slots, text)
        if expected_amount is not None:
            assign("expectedAmount", expected_amount)
        expected_term = self._extract_expected_term(slots, text)
        if expected_term is not None:
            assign("expectedTerm", expected_term)
        loan_purpose = self._extract_loan_purpose(text)
        if loan_purpose:
            assign("loanPurpose", loan_purpose)

        return values, provided

    def _extract_amount(self, slots: Dict[str, Any], text: str, slot_keys: List[str], keywords: List[str]) -> Optional[float]:
        for key in slot_keys:
            value = slots.get(key)
            if value is not None and value != "":
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
        for keyword in keywords:
            match = re.search(
                rf"{keyword}[：:\s]*(?:提高到|提升到|增加到|改成|改为|调整为|变成|设置为|按|如果是|是|为|到)?[：:\s]*([0-9]+(?:\.[0-9]+)?|[零一二两三四五六七八九十百千万]+)(万|元)?",
                text,
            )
            if match:
                amount = self._parse_amount_token(match.group(1))
                if amount is None:
                    continue
                return amount * (10000 if match.group(2) == "万" else 1)
        return None

    def _extract_debt(self, slots: Dict[str, Any], text: str) -> Optional[float]:
        for key in ["debtAmount", "debt_amount", "existing_debt"]:
            value = slots.get(key)
            if value is not None and value != "":
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
        if any(keyword in text for keyword in ["没有负债", "无负债", "零负债", "没有贷款", "无贷款"]):
            return 0.0
        match = re.search(
            r"(?:负债|已有贷款|欠款|贷款余额)[：:\s]*([0-9]+(?:\.[0-9]+)?|[零一二两三四五六七八九十百千万]+)(万|元)?",
            text,
        )
        if match:
            amount = self._parse_amount_token(match.group(1))
            if amount is None:
                return None
            return amount * (10000 if match.group(2) == "万" else 1)
        return None

    def _extract_credit_score(self, slots: Dict[str, Any], text: str) -> Optional[int]:
        for key in ["creditScore", "credit_score"]:
            value = slots.get(key)
            if value is not None and value != "":
                try:
                    return int(value)
                except (TypeError, ValueError):
                    pass
        if "征信良好" in text or "征信正常" in text or "无逾期" in text:
            return 720
        if "征信一般" in text:
            return 650
        if "征信差" in text or "有逾期" in text:
            return 580
        match = re.search(r"信用分[：:\s]*([0-9]{2,3})", text)
        if match:
            return int(match.group(1))
        return None

    def _extract_job_type(self, slots: Dict[str, Any], text: str) -> Optional[str]:
        for key in ["jobType", "job_type", "work_type"]:
            value = slots.get(key)
            if value:
                return str(value).strip()
        patterns = [
            r"(?:工作是|工作类型是|职业是|我是|工作)[：:\s]*([^\s，。；、,]+)",
            r"(?:工作是|职业是|工作类型是)\s*([^\s，。；、,]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip().removeprefix("做")
        return None

    def _extract_work_years(self, slots: Dict[str, Any], text: str) -> Optional[int]:
        for key in ["workYears", "work_years"]:
            value = slots.get(key)
            if value is not None and value != "":
                try:
                    return int(value)
                except (TypeError, ValueError):
                    pass
        match = re.search(r"([0-9]+)(?:年)(?:工作经验|工龄|工作经历|工作经验)?", text)
        if match:
            return int(match.group(1))
        return None

    def _extract_expected_amount(self, slots: Dict[str, Any], text: str) -> Optional[float]:
        for key in ["expectedAmount", "expected_amount", "loan_amount"]:
            value = slots.get(key)
            if value is not None and value != "":
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
        match = re.search(
            r"(?:期望(?:能)?贷|想贷|贷款金额|申请金额|需要|希望能贷)[：:\s]*([0-9]+(?:\.[0-9]+)?|[零一二两三四五六七八九十百千万]+)(万|元)?",
            text,
        )
        if match:
            if text[match.end(1):].startswith("笔"):
                return None
            amount = self._parse_amount_token(match.group(1))
            if amount is None:
                return None
            return amount * (10000 if match.group(2) == "万" else 1)
        return None

    def _extract_expected_term(self, slots: Dict[str, Any], text: str) -> Optional[int]:
        for key in ["expectedTerm", "expected_term", "expected_loan_term"]:
            value = slots.get(key)
            if value is not None and value != "":
                try:
                    return int(value)
                except (TypeError, ValueError):
                    pass
        match = re.search(r"(?:分|期限|分期|还清)[：:\s]*([0-9]+)(年|个月|月|期)", text)
        if match:
            value = int(match.group(1))
            unit = match.group(2)
            if unit == "年":
                return value * 12
            return value
        match = re.search(r"([0-9]+)(年|个月|月|期)(?:还清|分期|期限)?", text)
        if match:
            value = int(match.group(1))
            unit = match.group(2)
            if unit == "年":
                return value * 12
            return value
        return None

    def _extract_loan_purpose(self, text: str) -> Optional[str]:
        if "周转" in text:
            return "资金周转"
        if "购车" in text or "买车" in text:
            return "购车"
        if "装修" in text:
            return "装修"
        if "教育" in text:
            return "教育"
        if "经营" in text:
            return "经营"
        return None

    def _extract_current_profile_fields(self, context: AgentContext) -> Dict[str, Any]:
        text = context.userMessage or ""
        slots = dict(context.intentResult.slots or {}) if context.intentResult else {}
        fields, _ = self._extract_profile_fields_from_text(text, slots)
        return fields

    def extract_current_profile_updates(self, context: AgentContext) -> Dict[str, Any]:
        return self._extract_current_profile_fields(context)

    def _extract_profile_from_history(self, context: AgentContext) -> Dict[str, Any]:
        history_fields: Dict[str, Any] = {}
        history = list(context.history or [])
        if history:
            history = history[:-1]
        user_messages = [item.get("message", "") for item in history if item.get("speaker") == "user"]
        for message in user_messages[-8:]:
            fields, _ = self._extract_profile_fields_from_text(message, {})
            self._merge_dict_fields(history_fields, fields, overwrite=True)
        return history_fields

    def _extract_profile_fields_from_text(self, text: str, slots: Dict[str, Any]) -> Tuple[Dict[str, Any], Set[str]]:
        values: Dict[str, Any] = {}
        provided: Set[str] = set()

        def assign(field: str, value: Any) -> None:
            if value is None or value == "":
                return
            values[field] = value
            provided.add(field)

        assign("monthlyIncome", self._extract_amount(slots, text, ["monthlyIncome", "monthly_income"], ["月收入", "月薪", "收入", "工资"]))
        assign("depositAmount", self._extract_amount(slots, text, ["depositAmount", "deposit_amount"], ["存款", "资产", "银行存款"]))
        debt_value = self._extract_debt(slots, text)
        if debt_value is not None:
            assign("debtAmount", debt_value)
        credit_score = self._extract_credit_score(slots, text)
        if credit_score is not None:
            assign("creditScore", credit_score)
        assign("jobType", self._extract_job_type(slots, text))
        work_years = self._extract_work_years(slots, text)
        if work_years is not None:
            assign("workYears", work_years)
        expected_amount = self._extract_expected_amount(slots, text)
        if expected_amount is not None:
            assign("expectedAmount", expected_amount)
        expected_term = self._extract_expected_term(slots, text)
        if expected_term is not None:
            assign("expectedTerm", expected_term)
        loan_purpose = self._extract_loan_purpose(text)
        if loan_purpose:
            assign("loanPurpose", loan_purpose)

        return values, provided

    def _merge_profile_fields(
        self,
        base_profile: Optional[CustomerProfile],
        supplementary_profiles: List[Dict[str, Any]],
        existing_profile: Optional[CustomerProfile],
        protect_base: bool,
        context: AgentContext,
    ) -> CustomerProfile:
        if base_profile is not None:
            merged = self._clone_profile(base_profile)
        else:
            identity_value = self._identity_value(context.customerIdentity) if context.customerIdentity else ""
            customer_id = identity_value or (existing_profile.customerId if existing_profile else f"temporary-{context.sessionId}")
            merged = CustomerProfile(customerId=customer_id)

        if protect_base:
            if existing_profile:
                self._apply_profile_values(merged, existing_profile, overwrite=False)
            for source in supplementary_profiles:
                self._apply_profile_values(merged, source, overwrite=False)
            return merged

        temp_profile = CustomerProfile(customerId=merged.customerId)
        history_source = supplementary_profiles[0] if len(supplementary_profiles) > 0 else {}
        current_source = supplementary_profiles[1] if len(supplementary_profiles) > 1 else {}
        if history_source:
            self._apply_profile_values(temp_profile, history_source, overwrite=True)
        if existing_profile:
            self._apply_profile_values(temp_profile, existing_profile, overwrite=True)
        if current_source:
            self._apply_profile_values(temp_profile, current_source, overwrite=True)
        if base_profile is not None:
            self._apply_profile_values(temp_profile, base_profile, overwrite=True)
        return temp_profile

    def _calculate_missing_fields(self, profile: CustomerProfile) -> List[str]:
        missing = []
        for field in self.REQUIRED_FIELDS:
            value = getattr(profile, field)
            if not self._field_has_meaningful_value(field, value):
                missing.append(field)
        return missing

    def _calculate_missing_fields_from_sources(self, sources: List[Dict[str, Any]]) -> List[str]:
        missing = []
        for field in self.REQUIRED_FIELDS:
            if not self._field_present_in_sources(field, sources):
                missing.append(field)
        return missing

    def _has_sufficient_manual_profile(self, fields: Dict[str, Any]) -> bool:
        core_fields = [
            "monthlyIncome",
            "depositAmount",
            "debtAmount",
            "creditScore",
            "jobType",
            "workYears",
            "expectedAmount",
            "expectedTerm",
        ]
        for field in core_fields:
            value = fields.get(field)
            if value is not None and value != "":
                return True
        return False

    def _merge_dict_fields(self, target: Dict[str, Any], source: Dict[str, Any], overwrite: bool = False) -> None:
        for field, value in (source or {}).items():
            if value is None or value == "":
                continue
            if not overwrite and field in target and target[field] not in [None, ""]:
                continue
            target[field] = value

    def _field_has_meaningful_value(self, field: str, value: Any) -> bool:
        if value is None or value == "":
            return False
        if field == "debtAmount":
            return True
        if field in {"monthlyIncome", "depositAmount", "creditScore", "workYears", "expectedAmount", "expectedTerm", "age"}:
            try:
                return float(value) > 0
            except (TypeError, ValueError):
                return False
        return True

    def _field_present_in_sources(self, field: str, sources: List[Dict[str, Any]]) -> bool:
        for source in sources:
            if field not in (source or {}):
                continue
            value = (source or {}).get(field)
            if value is None or value == "":
                continue
            if field == "debtAmount":
                return True
            if field in {"monthlyIncome", "depositAmount", "creditScore", "workYears", "expectedAmount", "expectedTerm", "age"}:
                try:
                    return float(value) > 0
                except (TypeError, ValueError):
                    continue
            return True
        return False

    def _clone_profile(self, profile: CustomerProfile) -> CustomerProfile:
        if hasattr(profile, "model_dump"):
            data = profile.model_dump()
        else:
            data = profile.dict()
        return CustomerProfile(**data)

    def _apply_profile_values(
        self,
        profile: CustomerProfile,
        source: Any,
        overwrite: bool = False,
    ) -> None:
        if isinstance(source, CustomerProfile):
            source_dict = source.model_dump() if hasattr(source, "model_dump") else source.dict()
        else:
            source_dict = dict(source or {})

        mapping = {
            "customerId": "customerId",
            "age": "age",
            "monthlyIncome": "monthlyIncome",
            "depositAmount": "depositAmount",
            "debtAmount": "debtAmount",
            "creditScore": "creditScore",
            "hasOverdue": "hasOverdue",
            "hasDishonestRecord": "hasDishonestRecord",
            "hasExecutedRecord": "hasExecutedRecord",
            "hasIllegalRecord": "hasIllegalRecord",
            "jobType": "jobType",
            "workYears": "workYears",
            "expectedAmount": "expectedAmount",
            "expectedTerm": "expectedTerm",
            "loanPurpose": "loanPurpose",
            "name": "name",
        }
        for field, key in mapping.items():
            value = source_dict.get(key)
            if value is None or value == "":
                continue
            current = getattr(profile, field)
            if not overwrite and current not in [None, "", 0, False]:
                continue
            setattr(profile, field, value)

    def _invalidate_results_if_profile_changed(
        self,
        context: AgentContext,
        old_profile: Optional[CustomerProfile],
        new_profile: CustomerProfile,
    ) -> None:
        changed = self._profile_changed(old_profile, new_profile)
        context.profileChanged = changed
        if not changed:
            return
        context.riskAssessmentResult = None
        context.productRecommendationResult = None
        context.finalAnswer = ""

    def _profile_changed(self, old_profile: Optional[CustomerProfile], new_profile: CustomerProfile) -> bool:
        if old_profile is None:
            return False
        for field in self.PROFILE_CHANGE_FIELDS:
            if getattr(old_profile, field, None) != getattr(new_profile, field, None):
                return True
        return False

    def _missing_fields_from_profile(self, profile: CustomerProfile) -> List[str]:
        return self._calculate_missing_fields(profile)

    def _missing_field_names_from_profile(self, profile: CustomerProfile) -> List[str]:
        return self._calculate_missing_fields(profile)

    def _set_completion_answer(self, context: AgentContext) -> None:
        if context.profileStatus == "formal_ready":
            context.finalAnswer = "已查询到客户画像，可以继续进行风险评估和产品推荐。"
        elif context.profileStatus == "temporary_ready":
            context.finalAnswer = "已基于您提供的信息构建临时画像，继续进行风险评估和产品推荐。"
        else:
            context.finalAnswer = ""

    def _missing_fields_message(self, missing: List[str]) -> str:
        if not missing:
            return "已补充完成，可以继续进行风险评估和产品推荐。"
        labels = [self.FIELD_LABELS.get(field, field) for field in missing]
        return "您还需要补充：" + "、".join(labels) + "。"

    def _lookup_failed_message(self, missing: List[str], first_time: bool) -> str:
        if not missing:
            return "已补充完成，可以继续进行风险评估和产品推荐。"
        if first_time:
            return (
                "暂未查询到对应客户画像。您也可以直接补充"
                + "、".join(self.FIELD_LABELS.get(field, field) for field in missing)
                + "，我可以基于您提供的信息进行初步测算和产品推荐。"
            )
        return self._missing_fields_message(missing)

    def _clarification_message(self, missing: List[str]) -> str:
        if not missing:
            return "已补充完成，可以继续进行风险评估和产品推荐。"
        return (
            "为了给您推荐合适的贷款产品，请先确认您是否为本行客户；"
            "如果无法查询客户画像，也可以直接补充"
            + "、".join(self.FIELD_LABELS.get(field, field) for field in missing)
            + "，我可以基于您提供的信息进行初步测算和产品推荐。"
        )

    def _has_any_manual_input(self, manual_values: Dict[str, Any]) -> bool:
        return bool(manual_values)

    def _optional_float(self, value: Any) -> Optional[float]:
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _optional_int(self, value: Any) -> Optional[int]:
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _parse_amount_token(self, token: str) -> Optional[float]:
        if token is None:
            return None
        token = str(token).strip().replace("两", "二")
        if token == "":
            return None
        try:
            return float(token)
        except (TypeError, ValueError):
            pass
        value = self._parse_chinese_integer(token)
        return float(value) if value is not None else None

    def _parse_chinese_integer(self, token: str) -> Optional[int]:
        if token is None:
            return None
        token = str(token).strip().replace("两", "二")
        if token == "":
            return None
        if token.isdigit():
            return int(token)

        digit_map = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
        unit_map = {"十": 10, "百": 100, "千": 1000}
        if "万" in token:
            left, _, right = token.partition("万")
            left_value = self._parse_chinese_integer(left) if left else 1
            right_value = self._parse_chinese_integer(right) if right else 0
            if left_value is None or right_value is None:
                return None
            return left_value * 10000 + right_value
        total = 0
        section = 0
        number = 0
        seen = False
        for char in token:
            if char in digit_map:
                number = digit_map[char]
                seen = True
            elif char in unit_map:
                seen = True
                unit = unit_map[char]
                if number == 0:
                    number = 1
                section += number * unit
                number = 0
            else:
                return None
        total += section + number
        return total if seen else None

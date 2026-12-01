from typing import Dict, Optional
from bank_loan_copilot_python.loan_app.models.customer_model import CustomerInfo
from bank_loan_copilot_python.common.pydantic_compat import model_to_dict


def _customer(
    customer_id: str,
    phone: Optional[str],
    name: str,
    age: int,
    income: float,
    credit_score: int,
    existing_loan_amount: float,
    max_loan: float,
    loan_purpose: str,
    deposit_amount: float = 0.0,
    has_overdue: bool = False,
    job_type: str = "",
    work_years: int = 0,
) -> CustomerInfo:
    """构造一条客户画像模拟数据。

    字段含义：
    - customer_id: 客户编号，用于系统内部唯一标识客户
    - phone: 客户手机号，作为当前项目的主要查询入口
    - name: 客户姓名
    - age: 客户年龄
    - income: 月收入/月薪
    - credit_score: 征信评分/信用分
    - existing_loan_amount: 现有负债/已有贷款余额
    - max_loan: 当前可参考的最高可贷额度
    - loan_purpose: 历史贷款用途或本次申请用途
    - deposit_amount: 存款或可用资产规模
    - has_overdue: 是否存在逾期记录
    - job_type: 工作类型/职业类型
    - work_years: 工作年限/工龄
    """
    return CustomerInfo(
        customer_id=customer_id,
        phone=phone,
        name=name,
        age=age,
        income=income,
        credit_score=credit_score,
        existing_loan_amount=existing_loan_amount,
        max_loan=max_loan,
        loan_purpose=loan_purpose,
        deposit_amount=deposit_amount,
        has_overdue=has_overdue,
        job_type=job_type,
        work_years=work_years,
    )


class CustomerToolClient:
    def __init__(self):
        # 模拟客户数据库：每条数据都包含客户画像的核心字段，用于测试画像查询、风险评估和产品推荐链路。
        # 这些字段分别表示：客户编号、手机号、姓名、年龄、月收入、征信评分、负债余额、授信上限、贷款用途、
        # 存款/资产、逾期情况、职业类型、工作年限。
        self.customers = {
            "17777777777": _customer("C001", "17777777777", "张三", 35, 18000, 760, 200000, 500000, "经营周转", 100000, True, "保安", 5),
            "C001": _customer("C001", "17777777777", "张三", 35, 18000, 760, 200000, 500000, "经营周转", 100000, True, "保安", 5),
            "CUST1": _customer("CUST1", "17777777777", "张三", 35, 18000, 760, 200000, 500000, "经营周转", 100000, True, "保安", 5),
            "18888888888": _customer("C002", "18888888888", "李四", 42, 25000, 720, 150000, 800000, "设备采购", 200000, False, "制造业", 10),
            "C002": _customer("C002", "18888888888", "李四", 42, 25000, 720, 150000, 800000, "设备采购", 200000, False, "制造业", 10),
            "CUST2": _customer("CUST2", "18888888888", "李四", 42, 25000, 720, 150000, 800000, "设备采购", 200000, False, "制造业", 10),
            "19999999999": _customer("C003", "19999999999", "王五", 29, 12000, 680, 50000, 300000, "运营资金", 50000, False, "个体经营", 3),
            "C003": _customer("C003", "19999999999", "王五", 29, 12000, 680, 50000, 300000, "运营资金", 50000, False, "个体经营", 3),
            "CUST3": _customer("CUST3", "19999999999", "王五", 29, 12000, 680, 50000, 300000, "运营资金", 50000, False, "个体经营", 3),
            "16666666666": _customer("C004", "16666666666", "赵六", 51, 42000, 805, 350000, 1500000, "房产置换", 300000, False, "企业主", 20),
            "C004": _customer("C004", "16666666666", "赵六", 51, 42000, 805, 350000, 1500000, "房产置换", 300000, False, "企业主", 20),
            "15555555555": _customer("C005", "15555555555", "钱七", 33, 9500, 610, 120000, 80000, "装修", 80000, True, "文职", 4),
            "C005": _customer("C005", "15555555555", "钱七", 33, 9500, 610, 120000, 80000, "装修", 80000, True, "文职", 4),
            "14444444444": _customer("C006", "14444444444", "孙八", 46, 56000, 790, 500000, 2000000, "设备采购", 500000, False, "企业主", 18),
            "C006": _customer("C006", "14444444444", "孙八", 46, 56000, 790, 500000, 2000000, "设备采购", 500000, False, "企业主", 18),
            "13333333333": _customer("C007", "13333333333", "周九", 27, 8000, 590, 30000, 50000, "消费周转", 20000, True, "服务业", 2),
            "C007": _customer("C007", "13333333333", "周九", 27, 8000, 590, 30000, 50000, "消费周转", 20000, True, "服务业", 2),
            "12222222222": _customer("C008", "12222222222", "吴十", 39, 32000, 735, 260000, 900000, "供应链采购", 150000, False, "供应链", 12),
            "C008": _customer("C008", "12222222222", "吴十", 39, 32000, 735, 260000, 900000, "供应链采购", 150000, False, "供应链", 12),
            "11111111111": _customer("C009", "11111111111", "郑十一", 44, 21000, 660, 180000, 280000, "汽车购置", 60000, False, "司机", 9),
            "C009": _customer("C009", "11111111111", "郑十一", 44, 21000, 660, 180000, 280000, "汽车购置", 60000, False, "司机", 9),
            "10000000000": _customer("C010", "10000000000", "王十二", 58, 68000, 830, 900000, 3000000, "房产抵押经营", 800000, False, "企业主", 25),
            "C010": _customer("C010", "10000000000", "王十二", 58, 68000, 830, 900000, 3000000, "房产抵押经营", 800000, False, "企业主", 25),
            "C011": _customer("C011", "10999999999", "刘十三", 31, 14500, 700, 40000, 220000, "教育", 50000, False, "教师", 6),
            "C012": _customer("C012", "10888888888", "陈十四", 36, 18500, 645, 160000, 180000, "普惠小微", 70000, True, "个体经营", 8),
            "C013": _customer("C013", "10777777777", "杨十五", 49, 27000, 720, 380000, 650000, "流动资金", 180000, False, "企业主", 16),
            "C014": _customer("C014", "10666666666", "黄十六", 41, 12000, 575, 95000, 60000, "短期周转", 30000, True, "配送", 7),
            "C015": _customer("C015", "10555555555", "林十七", 29, 24000, 755, 60000, 500000, "汽车抵押", 120000, False, "销售", 5),
            "C016": _customer("C016", "10444444444", "何十八", 53, 39000, 690, 760000, 850000, "经营扩张", 400000, False, "企业主", 22),
            "C017": _customer("C017", "10333333333", "高十九", 38, 15500, 625, 210000, 120000, "信用贷款", 50000, True, "文员", 11),
            "C018": _customer("C018", "10222222222", "马二十", 45, 61000, 810, 300000, 1800000, "供应链融资", 350000, False, "供应链", 15),
            "C019": _customer("C019", "10111111111", "许二一", 34, 11000, 600, 50000, 90000, "消费贷款", 25000, True, "服务业", 4),
            "C020": _customer("C020", "10000000001", "宋二二", 47, 48000, 780, 420000, 1200000, "设备更新", 260000, False, "企业主", 17),
        }

    def query_customer_by_phone(self, phone: str) -> Dict[str, object]:
        """按手机号优先查询模拟客户数据库，保留客户编号兼容回退。"""
        if not phone:
            return self._unknown_customer("")
        customer = self.customers.get(phone)
        if customer:
            return model_to_dict(customer)
        for item in self.customers.values():
            if item.phone == phone:
                return model_to_dict(item)
        return self._unknown_customer(phone)

    def query_customer(self, identifier: str) -> Dict[str, object]:
        """兼容旧入口：优先按手机号查，找不到再按客户编号查。"""
        customer = self.customers.get(identifier)
        if customer:
            return model_to_dict(customer)
        return self.query_customer_by_phone(identifier)

    def _unknown_customer(self, identifier: str) -> Dict[str, object]:
        # 未命中时返回一个结构完整但内容为空的画像，便于上游统一判断“查不到客户”。
        return {
            "customer_id": identifier,
            "phone": identifier,
            "name": "未知客户",
            "age": 0,
            "income": 0.0,
            "credit_score": 0,
            "existing_loan_amount": 0.0,
            "max_loan": 0.0,
            "loan_purpose": "",
            "deposit_amount": 0.0,
            "has_overdue": False,
            "has_dishonest_record": False,
            "has_executed_record": False,
            "has_illegal_record": False,
            "job_type": "",
            "work_years": 0,
        }

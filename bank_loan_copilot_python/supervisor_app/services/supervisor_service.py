import uuid
from datetime import datetime
from typing import Dict
from bank_loan_copilot_python.supervisor_app.models.task_context import TaskContext, LoanApplicationRequest, TaskStatus
from bank_loan_copilot_python.supervisor_app.workers.celery_worker import dispatch_process_task
from bank_loan_copilot_python.supervisor_app.services.persistence import save_context, load_context


class SupervisorService:
    def __init__(self):
        # 内存缓存用于快速访问；Redis 为 TaskContext 的主存储
        self.tasks: Dict[str, TaskContext] = {}

    def submit_application(self, request: LoanApplicationRequest) -> Dict[str, str]:
        """提交贷款审批申请并异步启动多 Agent 协同流程（通过 Celery）。

        提交时会将初始 `TaskContext` 持久化到 Redis 并返回 `task_id`。
        """
        task_id = str(uuid.uuid4())
        context = TaskContext(task_id=task_id, request_data=request, current_step="supervisor", status=TaskStatus.running)
        # persist initial context
        save_context(context)
        # enqueue async task
        dispatch_process_task(task_id)
        # keep in local cache as well
        self.tasks[task_id] = context
        return {"task_id": task_id, "status": str(context.status)}

    def get_status(self, task_id: str) -> Dict[str, str]:
        """查询指定任务当前执行状态及当前步骤，优先从 Redis 中读取持久化状态。"""
        ctx = load_context(task_id)
        if not ctx:
            return {"error": "task not found"}
        return {"task_id": ctx.task_id, "status": str(ctx.status), "current_step": ctx.current_step}

    def get_result(self, task_id: str) -> Dict[str, any]:
        """查询指定任务的最终执行结果和各 Agent 返回内容（从 Redis 加载）。"""
        ctx = load_context(task_id)
        if not ctx:
            return {"error": "task not found"}
        return {"task_id": ctx.task_id, "status": str(ctx.status), "agent_results": ctx.agent_results}

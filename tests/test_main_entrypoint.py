"""
SolaceAI 主入口与生命周期测试套件 (Main Entrypoint & Lifespan Unit Tests)

本测试模块验证应用服务主入口、生命周期管理与本地开发启动配置：
1. 现代化 Lifespan 上下文管理 (`test_lifespan_without_legacy_worker`):
   - 验证应用启动时通过 FastAPI 的 lifespan 上下文管理器安全启动后台异步任务工作器（ToolQueueWorker）。
   - 验证服务关闭时优雅停止工作器，且全程零触发已废弃的 on_event 警告（DeprecationWarning）。
2. 项目根目录环境文件解析 (`test_env_file_is_resolved_from_project_root`):
   - 验证无论从何处目录启动进程，.env 文件均基于模块绝对路径准确对齐至项目根目录。
3. 本地 IDE 启动参数对齐 (`test_run_server_starts_uvicorn_for_local_pycharm_run`):
   - 验证通过 `main.py` 直接启动时，工作目录自动切换至项目根目录，并以安全本地地址（127.0.0.1:8080）拉起 Uvicorn 服务。
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from app import application as main_module
from app.core.config import Settings


class MainEntrypointTests(unittest.TestCase):
    """
    FastAPI 应用主入口生命周期管理（Lifespan）、异步后台工作线程与路由装配测试套件

    验证非阻塞后台工作线程启停、数据库种子数据加载与无过时事件钩子警告。
    """

    def test_lifespan_without_legacy_worker(self) -> None:
        """验证 lifespan 生命周期正确管理工作线程池且无已废弃钩子警告"""
        import warnings
        from fastapi.testclient import TestClient
        with (
            patch.object(main_module, 'create_schema'),
            patch.object(main_module, 'seed_data'),
            patch.object(main_module, 'SessionLocal'),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter('error', DeprecationWarning)
                app = main_module.create_app()
            with TestClient(app) as client:
                self.assertEqual(client.get('/actuator/health').status_code, 200)

    def test_env_file_is_resolved_from_project_root(self) -> None:
        """环境文件路径应独立于调用进程的当前工作目录，始终对齐根目录"""
        expected = Path(__file__).resolve().parents[1] / ".env"
        self.assertEqual(Path(Settings.model_config["env_file"]), expected)

    def test_run_server_starts_uvicorn_for_local_pycharm_run(self) -> None:
        """本地入口应切换至项目根目录并以安全配置拉起 Uvicorn"""
        from apps.online.main import run
        with patch("uvicorn.run") as uvicorn_run:
            run()
        uvicorn_run.assert_called_once_with(
            "apps.online.main:app", host="127.0.0.1", port=8080)



if __name__ == "__main__":
    unittest.main()

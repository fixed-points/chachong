from django.apps import AppConfig
import os


class CheckerConfig(AppConfig):
    name = 'checker'

    def ready(self):
        import checker.signals  # noqa: F401
        if os.environ.get('RUN_MAIN') == 'true':
            try:
                from checker.task_queue import bootstrap_pending_tasks
                bootstrap_pending_tasks()
            except Exception:
                pass

import os
import queue
import threading

from django.db import close_old_connections
from django.utils import timezone

from checker.models import CheckTask, ComparisonResult
from checker.services import compute_submission_integrity_scores, run_similarity_pipeline


_TASK_QUEUE = queue.Queue()
_WORKER = None
_LOCK = threading.Lock()


def _should_run_worker():
    return 'test' not in os.sys.argv


def ensure_worker_running():
    global _WORKER
    if not _should_run_worker():
        return
    with _LOCK:
        if _WORKER and _WORKER.is_alive():
            return
        _WORKER = threading.Thread(target=_worker_loop, name='checker-task-worker', daemon=True)
        _WORKER.start()


def enqueue_check_task(task_id):
    ensure_worker_running()
    _TASK_QUEUE.put(task_id)


def bootstrap_pending_tasks():
    if not _should_run_worker():
        return
    ensure_worker_running()
    for task_id in CheckTask.objects.filter(status='pending').values_list('id', flat=True):
        _TASK_QUEUE.put(task_id)


def _worker_loop():
    while True:
        task_id = _TASK_QUEUE.get()
        try:
            process_check_task(task_id)
        finally:
            _TASK_QUEUE.task_done()


def process_check_task(task_id):
    close_old_connections()
    task = CheckTask.objects.select_related('assignment', 'assignment__course', 'created_by').get(id=task_id)
    assignment = task.assignment
    submissions = [item for item in assignment.submissions.select_related('student') if item.normalized_content]

    task.status = 'running'
    task.started_at = timezone.now()
    task.submission_count = len(submissions)
    task.summary = '任务已进入异步队列，正在执行批量查重。'
    task.save(update_fields=['status', 'started_at', 'submission_count', 'summary'])

    if len(submissions) < 2:
        task.status = 'failed'
        task.finished_at = timezone.now()
        task.summary = '至少需要两份有效提交才能开始查重。'
        task.save(update_fields=['status', 'finished_at', 'summary'])
        return

    try:
        ComparisonResult.objects.filter(task=task).delete()
        results = run_similarity_pipeline(submissions, assignment.similarity_threshold)
        suspicious = 0
        total_similarity = 0.0
        highest = 0.0
        algorithm_names = []

        for item in results:
            total_similarity += item['similarity']
            highest = max(highest, item['similarity'])
            algorithm_names.append(item['algorithm'])
            if item['similarity'] >= assignment.similarity_threshold:
                suspicious += 1
            ComparisonResult.objects.create(
                assignment=assignment,
                task=task,
                left_submission=item['left'],
                right_submission=item['right'],
                algorithm=item['algorithm'],
                similarity=item['similarity'],
                quick_similarity=item['quick_similarity'],
                risk_level=item['risk_level'],
                matched_length=item['matched_length'],
                highlight_left=item['highlight_left'],
                highlight_right=item['highlight_right'],
                detail=item['detail'],
            )

        created_results = list(task.results.select_related('left_submission', 'right_submission'))
        snapshots = compute_submission_integrity_scores(created_results, submissions)
        for submission in submissions:
            snapshot = snapshots.get(submission.id)
            if not snapshot:
                continue
            submission.integrity_score = snapshot['score']
            submission.integrity_level = snapshot['level']
            submission.integrity_note = snapshot['note']
            submission.save(update_fields=['integrity_score', 'integrity_level', 'integrity_note'])

        task.status = 'completed'
        task.finished_at = timezone.now()
        task.suspicious_pairs_count = suspicious
        task.highest_similarity = highest
        task.average_similarity = total_similarity / len(results) if results else 0.0
        task.algorithm_summary = 'SimHash 粗筛 + TF-IDF / 深度语义 / Token-LCS / AST 混合策略'
        if not any('深度语义编码' in name for name in algorithm_names):
            task.algorithm_summary = 'SimHash 粗筛 + 文本/代码精查 + AST(部分语言)'
        task.summary = '本次任务共对 %s 份作业进行了两两比较，生成 %s 条结果，其中 %s 条超过阈值 %.0f%%。' % (
            len(submissions), len(results), suspicious, assignment.similarity_threshold * 100
        )
        task.save()
    except Exception as exc:
        task.status = 'failed'
        task.finished_at = timezone.now()
        task.summary = '异步查重任务失败：%s' % exc
        task.save(update_fields=['status', 'finished_at', 'summary'])

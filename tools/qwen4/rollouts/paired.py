"""Run independent game state machines against a single synchronous MLX owner."""
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue
from threading import Lock


def paired_play(play, infer, access, width=2):
    """Only the caller thread performs inference. Each member has one request in flight."""
    inbox = Queue()
    guard = Lock()

    def check():
        with guard:
            access()

    def member(index):
        def generate(messages, seed):
            reply = Future()
            inbox.put((index, (messages,seed), reply))
            return reply.result()
        try:
            play(index, generate, check)
        finally:
            inbox.put((index, None, None))

    if width not in (2, 4, 8, 16):
        raise ValueError("Unsupported game batch")
    live = set(range(width))
    error = None
    with ThreadPoolExecutor(max_workers=width) as pool:
        tasks = [pool.submit(member, i) for i in sorted(live)]
        while live:
            pending = {}
            while len(pending) < len(live):
                i, request, reply = inbox.get()
                if request is None:
                    live.remove(i)
                else:
                    pending[i] = (request, reply)
            if not pending:
                break
            ids = sorted(pending)
            if error is None:
                try:
                    check()
                    replies = infer([pending[i][0] for i in ids])
                    if len(replies) != len(ids):
                        raise ValueError("Batch lost a trajectory")
                except BaseException as exc:
                    error = exc
            for j,i in enumerate(ids):
                if error is None:
                    pending[i][1].set_result(replies[j])
                else:
                    pending[i][1].set_exception(error)
        for task in tasks:
            task.result()
    if error is not None:
        raise error

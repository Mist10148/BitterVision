"""Bounded process teardown shared by the local inference workers."""


def process_exited(process):
    if process is None:
        return True
    try:
        return process.pid is None or not process.is_alive()
    except ValueError:
        # multiprocessing closes handles only after the process has exited.
        return True
    except OSError:
        return False


def stop_process(process):
    """Confirm exit before a worker can replace a process or reuse its queues."""
    for operation in ('terminate', 'kill'):
        if process_exited(process):
            return True
        try:
            getattr(process, operation)()
        except (OSError, ValueError):
            pass
        try:
            process.join(timeout=.25)
        except (AssertionError, ValueError):
            return process_exited(process)
        except OSError:
            return False
    return process_exited(process)


def close_channels(*channels):
    for channel in channels:
        if channel is not None:
            channel.cancel_join_thread()
            channel.close()

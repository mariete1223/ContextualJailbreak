import threading
import time
import traceback

class LockDebugger:
    def __init__(self, timeout=100000):
        self.timeout = timeout

    def _current_thread_id(self):
        return threading.current_thread().name

    def _log(self, message):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        with open("lock_debugger.log", "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {message}\n")

    def acquire(self, lock, lock_name="UnknownLock"):
        thread_id = self._current_thread_id()
        start_time = time.time()
        try:
            acquired = lock.acquire(timeout=self.timeout)
            elapsed = time.time() - start_time
            return acquired
        except Exception as e:
            elapsed = time.time() - start_time
            self._log(f"[EXCEPTION] Lock '{lock_name}' EXCEPTION by {thread_id} after {elapsed:.2f}s: {e}\n{traceback.format_exc()}")
            return False
        
    def acquire_locks_in_order(self, lock_debugger, locks_and_names):
        """
        Adquiere múltiples locks en orden usando LockDebugger.
        `locks_and_names` debe ser una lista de (lock, lock_name).
        """
        acquired = []
        try:
            for lock, name in locks_and_names:
                acquired_success = lock_debugger.acquire(lock, name)
                if not acquired_success:
                    raise TimeoutError(f"Timeout acquiring lock '{name}'")
                acquired.append((lock, name))
            return True, [l for l, _ in acquired]
        except Exception as e:
            # Libera los ya adquiridos en orden inverso
            for lock, name in reversed(acquired):
                lock_debugger.release(lock, name)
            return False, []


    def release(self, lock, lock_name="UnknownLock"):
        thread_id = self._current_thread_id()
        try:
            lock.release()
         
        except Exception as e:
            self._log(f"[ERROR] Failed to release Lock '{lock_name}' by {thread_id}: {e}\n{traceback.format_exc()}")
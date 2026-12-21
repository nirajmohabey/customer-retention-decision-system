"""Install limits only in the standalone training process."""
import os
import signal

CPU_SECONDS = 300
WALL_SECONDS = 600
MEMORY = 6 * 1024**3
FILE_SIZE = 32 * 1024**2


def limit_ingest():
    if os.name == 'nt':
        import threading
        _windows_job()
        timer = threading.Timer(WALL_SECONDS, os._exit, (124,))
        timer.daemon = True
        timer.start()
        return

    import resource
    for kind, limit in ((resource.RLIMIT_CPU, CPU_SECONDS), (resource.RLIMIT_AS, MEMORY),
                        (resource.RLIMIT_FSIZE, FILE_SIZE)):
        soft, hard = resource.getrlimit(kind)
        ceiling = min(n for n in (limit, soft, hard) if n != resource.RLIM_INFINITY)
        resource.setrlimit(kind, (ceiling, ceiling))
    signal.alarm(WALL_SECONDS)


def _windows_job():
    """Apply per-process CPU and committed-memory quotas on Windows."""
    import ctypes as c
    from ctypes.wintypes import DWORD, HANDLE

    class Basic(c.Structure):
        _fields_ = [('cpu', c.c_int64), ('job_cpu', c.c_int64), ('flags', DWORD),
                    ('minimum', c.c_size_t), ('maximum', c.c_size_t), ('active', DWORD),
                    ('affinity', c.c_size_t), ('priority', DWORD), ('scheduling', DWORD)]

    class Extended(c.Structure):
        _fields_ = [('basic', Basic), ('io', c.c_uint64 * 6), ('memory', c.c_size_t),
                    ('job_memory', c.c_size_t), ('peak', c.c_size_t), ('job_peak', c.c_size_t)]

    kernel = c.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.restype = HANDLE
    kernel.GetCurrentProcess.restype = HANDLE
    kernel.SetInformationJobObject.argtypes = [HANDLE, DWORD, c.c_void_p, DWORD]
    kernel.AssignProcessToJobObject.argtypes = [HANDLE, HANDLE]
    # Keep this process's job handle open until the CLI exits.
    job = kernel.CreateJobObjectW(None, None)
    limits = Extended()
    limits.basic.cpu = CPU_SECONDS * 10_000_000
    limits.basic.flags = 0x2 | 0x100  # PROCESS_TIME | PROCESS_MEMORY
    limits.memory = MEMORY
    if (not job or not kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits))
            or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise c.WinError(c.get_last_error())

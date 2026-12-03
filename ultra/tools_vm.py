"""A machine inside the machine: real VMs, driven by whichever backend exists.

A VM is not a container. It has its own kernel, so it can run a boot loader, a
syscall that the host forbids, or an operating system that is not this one. This
toolset drives the three that are practical to script:

- ``lima`` (``limactl``) — a Linux VM on macOS with a template name, the least
  setup, and a shell that behaves like ssh;
- ``qemu`` (``qemu-system-x86_64``) — any disk image, with an explicit memory,
  cpu count and an ssh port forward so the host can reach the guest;
- ``vagrant`` — an existing Vagrantfile in the workspace.

Each started VM is a runtime record under ``.ultra/vm`` with its pid, so it can
be inspected and stopped later, and ``vm.exec`` refuses politely when a backend
has no exec path instead of shelling out blindly.
"""

from __future__ import annotations

import asyncio
import shutil
import time

from ultra import guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "vm"
DOMAINS = {"general", "code-dev", "data-analysis"}
OBJ = {"type": "object", "properties": {}}
BACKENDS = {
    "lima": "limactl",
    "qemu": "qemu-system-x86_64",
    "vagrant": "vagrant",
}


async def _run(argv: list[str], timeout: float = 60.0) -> tuple[int, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.DEVNULL,
            env=guard.safe_env(),
            start_new_session=True,
        )
    except OSError as exc:
        return 127, f"{type(exc).__name__}: {exc}"
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, f"timed out after {timeout:.0f}s"
    return proc.returncode or 0, out.decode("utf-8", "replace")


def _available() -> dict[str, str]:
    return {name: shutil.which(binary) or "" for name, binary in BACKENDS.items()}


@tool(
    "vm.status",
    "Report which VM backends are installed (lima, qemu, vagrant) and the VMs recorded here.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def vm_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    found = _available()
    usable = {name: path for name, path in found.items() if path}
    sessions = runtime.listing(ctx, AREA)
    data = {"backends": found, "sessions": sessions, "running": [s for s in sessions if s.get("alive")]}
    if not usable:
        return ToolOutcome.failure(
            "no VM backend installed: install lima (limactl), qemu-system-x86_64 or vagrant",
            **data,
        )
    return ToolOutcome.success(
        f"backends: {', '.join(sorted(usable))}; {len(data['running'])} of {len(sessions)} VM(s) running",
        **data,
    )


@tool(
    "vm.list",
    "List VMs the backend knows about, plus the ones this workspace started.",
    {
        "type": "object",
        "properties": {
            "backend": {"type": "string", "enum": ["auto", "lima", "qemu", "vagrant"], "_required": False}
        },
    },
    idempotent=True,
    domains=DOMAINS,
)
async def vm_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    found = _available()
    backend = str(args.get("backend") or "auto").strip().lower()
    rows: dict[str, list] = {}
    if backend in {"auto", "lima"} and found["lima"]:
        code, out = await _run([found["lima"], "list"], timeout=40)
        if code == 0:
            rows["lima"] = [ln for ln in out.splitlines()[1:] if ln.strip()]
    if backend in {"auto", "qemu"} and found["qemu"]:
        images = sorted(
            str(p.relative_to(ctx.workspace.resolve()))
            for p in ctx.workspace.rglob("*")
            if p.suffix in {".qcow2", ".img", ".iso"} and p.is_file()
        )
        rows["qemu"] = images[:40]
    if backend in {"auto", "vagrant"} and found["vagrant"]:
        if (ctx.workspace / "Vagrantfile").is_file():
            code, out = await _run([found["vagrant"], "global-status"], timeout=60)
            if code == 0:
                rows["vagrant"] = [ln for ln in out.splitlines() if ln.strip()]
    sessions = runtime.listing(ctx, AREA)
    if not any(rows.values()) and not sessions:
        return ToolOutcome.success(
            "no VMs found (no lima instances, no disk images in the workspace, no Vagrantfile)",
            backends=found,
            vms=rows,
            sessions=sessions,
        )
    text = "\n".join(
        [f"{name}: {len(items)}" for name, items in rows.items() if items]
        + [f"started here: {len(sessions)}"]
    )
    return ToolOutcome.success(text, backends=found, vms=rows, sessions=sessions)


@tool(
    "vm.start",
    "Start a VM: a lima instance by template, a qemu disk image, or the workspace Vagrantfile.",
    {
        "type": "object",
        "properties": {
            "backend": {"type": "string", "enum": ["auto", "lima", "qemu", "vagrant"], "_required": False},
            "name": {"type": "string", "description": "instance name", "_required": False},
            "image": {"type": "string", "description": "qemu disk image inside the workspace", "_required": False},
            "cpus": {"type": "integer", "_required": False},
            "memory_mb": {"type": "integer", "_required": False},
            "ssh_port": {"type": "integer", "description": "host port forwarded to guest ssh", "_required": False},
        },
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def vm_start(args: dict, ctx: ToolContext) -> ToolOutcome:
    found = _available()
    wanted = str(args.get("backend") or "auto").strip().lower()
    order = [wanted] if wanted != "auto" else ["lima", "qemu", "vagrant"]
    backend = next((name for name in order if found.get(name)), "")
    if not backend:
        return ToolOutcome.failure(
            f"no usable VM backend (asked for {wanted}); install lima, qemu or vagrant"
        )
    cpus = guard.arg_int(args, "cpus", 2, lo=1, hi=16)
    memory = guard.arg_int(args, "memory_mb", 2048, lo=512, hi=32768)
    name = str(args.get("name") or f"ultra-{int(time.time())}").strip()
    ident = f"vm{int(time.time() * 1000)}"

    if backend == "lima":
        argv = [found["lima"], "start", "--tty=false", "--cpus", str(cpus),
                "--memory", str(memory), name]
        out = runtime.start(ctx, AREA, ident, argv, name=name)
        if out.ok:
            out.data["backend"] = "lima"
            out.summary += f"; shell with limactl shell {name}"
        return out

    if backend == "qemu":
        image = runtime.inside(ctx, str(args.get("image") or ""))
        if image is None or not image.is_file():
            return ToolOutcome.failure(
                "qemu needs image: a .qcow2/.img/.iso inside the workspace"
            )
        ssh_port = guard.arg_int(args, "ssh_port", 2222)
        if not 1 <= ssh_port <= 65535:
            return ToolOutcome.failure("ssh_port must be between 1 and 65535")
        argv = [
            found["qemu"], "-m", str(memory), "-smp", str(cpus),
            "-drive", f"file={image},if=virtio",
            "-netdev", f"user,id=net0,hostfwd=tcp::{ssh_port}-:22",
            "-device", "virtio-net-pci,netdev=net0",
            "-nographic",
        ]
        out = runtime.start(ctx, AREA, ident, argv, name=name)
        if out.ok:
            out.data.update(backend="qemu", image=str(image), ssh_port=ssh_port)
            out.summary += f"; ssh -p {ssh_port} <user>@127.0.0.1 once the guest is up"
        return out

    if not (ctx.workspace / "Vagrantfile").is_file():
        return ToolOutcome.failure("no Vagrantfile in the workspace")
    out = runtime.start(
        ctx, AREA, ident, [found["vagrant"], "up", "--no-tty"], name=name,
        cwd=str(ctx.workspace.resolve()),
    )
    if out.ok:
        out.data["backend"] = "vagrant"
        out.summary += "; reach it with vagrant ssh"
    return out


@tool(
    "vm.exec",
    "Run a command inside a running VM (lima shell, qemu via ssh, vagrant ssh -c).",
    {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "record id from vm.start"},
            "command": {"type": "string"},
            "user": {"type": "string", "_required": False},
            "timeout": {"type": "number", "_required": False},
        },
        "required": ["id", "command"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
    max_runtime_s=180.0,
)
async def vm_exec(args: dict, ctx: ToolContext) -> ToolOutcome:
    meta, bad = runtime.record(ctx, AREA, str(args.get("id") or "").strip())
    if bad:
        return bad
    command = str(args.get("command") or "").strip()
    if not command:
        return ToolOutcome.failure("command is empty")
    timeout = guard.arg_float(args, "timeout", 60.0, lo=2.0, hi=180.0)
    backend = str(meta.get("backend") or "").strip().lower()
    name = str(meta.get("name") or meta.get("id"))
    found = _available()

    if backend == "lima" and found["lima"]:
        argv = [found["lima"], "shell", name, "--", "/bin/sh", "-lc", command]
    elif backend == "qemu" and shutil.which("ssh"):
        port = int(meta.get("ssh_port") or 2222)
        user = str(args.get("user") or "root")
        argv = [
            "ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10",
            "-p", str(port), f"{user}@127.0.0.1", command,
        ]
    elif backend == "vagrant" and found["vagrant"]:
        argv = [found["vagrant"], "ssh", "-c", command]
    else:
        return ToolOutcome.failure(
            f"cannot exec into a {backend or 'unknown'} VM with the tools on this host",
            backend=backend,
        )
    code, out = await _run(argv, timeout=timeout)
    body = _truncate(out.strip(), 12_000)
    if code != 0:
        return ToolOutcome.failure(
            f"exit {code}: {body or '(no output)'}", backend=backend, exit_code=code
        )
    return ToolOutcome.success(body or "(no output)", backend=backend, exit_code=code)


@tool(
    "vm.stop",
    "Stop a VM started here: the process group, or the backend's own stop for lima and vagrant.",
    {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "force": {"type": "boolean", "_required": False},
        },
        "required": ["id"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
    max_runtime_s=180.0,
)
async def vm_stop(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    meta, bad = runtime.record(ctx, AREA, ident)
    if bad:
        return bad
    backend = str(meta.get("backend") or "").lower()
    found = _available()
    name = str(meta.get("name") or ident)
    force = bool(args.get("force"))
    if backend == "lima" and found["lima"] and runtime.alive(int(meta.get("pid") or 0)):
        argv = [found["lima"], "stop", "--force" if force else "--tty=false", name]
        code, out = await _run(argv, timeout=150)
        if code != 0:
            return ToolOutcome.failure(f"limactl stop failed: {_truncate(out, 300)}")
        return ToolOutcome.success(f"lima instance {name} stopped", id=ident, backend=backend)
    if backend == "vagrant" and found["vagrant"]:
        code, out = await _run([found["vagrant"], "halt", "--force"], timeout=150)
        if code != 0:
            return ToolOutcome.failure(f"vagrant halt failed: {_truncate(out, 300)}")
        return ToolOutcome.success(f"vagrant VM halted ({name})", id=ident, backend=backend)
    out = await asyncio.to_thread(runtime.stop, ctx, AREA, ident)
    if out.ok:
        out.data["backend"] = backend
    return out

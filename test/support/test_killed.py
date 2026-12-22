"""The self-tests of what the steps of specs-v5 do to containers, on a Linux host with `ctr`: what
is killed really is, a memory limit with no swap kills, and the mounts are as the scenarios need.
They are skipped where there is no `ctr`, and need no image (test_support.py, Containers).
"""
import shutil
import time
import unittest
from pathlib import Path

from support import containers, images, left, servers
from support.test_support import OnTheHostsUsr

# Takes memory until it is killed, once it has made itself the one the kernel picks.
GREEDY = ("import os\nopen('/proc/self/oom_score_adj', 'w').write('1000')\nheld = []\n"
          "while True: held.append(bytearray(os.urandom(1 << 20)))")


def wait_for(done, seconds=20):
    deadline = time.monotonic() + seconds
    while not done():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.1)
    return True


@unittest.skipUnless(shutil.which("ctr"), "needs ctr")
class Killed(OnTheHostsUsr, unittest.TestCase):
    def running(self, command, n, **kw):
        """A container in which `n` processes run."""
        c = self.start(command, **kw)

        def there():
            try:
                return len(c.processes()) >= n
            except images.Missing:
                return False
        self.assertTrue(wait_for(there), f"{command} did not start {n} processes: {c.log()}")
        return c

    def test_every_process_is_killed(self):
        c = self.running(["sh", "-c", "trap '' TERM; sh -c 'sleep 60 & wait' & wait"], 3)
        ran = c.kill()
        self.assertGreaterEqual(len(ran), 3)
        self.assertEqual((containers.running(ran), c.wait(0)), ({}, 137))

    def test_what_has_ended_cannot_be_killed(self):
        c = self.start(["true"])
        self.assertEqual(c.wait(20), 0)
        with self.assertRaises(AssertionError):
            c.kill()

    def test_one_process_alone_is_killed(self):
        c = self.running(["sh", "-c", "sleep 61 & sleep 62 & while :; do sleep 1 & wait $!; done"], 4)
        found = {p["command"]: (k, p) for k, p in c.processes().items()}
        (key, process), (other, kept) = found["sleep 61"], found["sleep 62"]
        c.kill_only({key: process})
        self.assertEqual(containers.running({key: process, other: kept}), {other: kept})
        self.assertTrue(c.alive())

    def test_a_shell_outlives_what_it_started(self):
        """As BS-93's does: `academia` is a program of the test's here, with a child that goes on."""
        folder = self.shared()
        program = folder / "academia"
        program.write_text("#!/bin/sh\nsh -c 'trap \"\" HUP TERM; while :; do sleep 1; done' &\n"
                           "while :; do sleep 1; done\n")
        program.chmod(0o755)
        c = self.running(["/bin/sh", "-c", servers.OUTLIVES, "sh", "serve"], 4,
                         mounts=[containers.bind(folder, "/work")], env=["PATH=/work:/usr/bin"])
        processes = {}

        def there():
            processes.clear()
            processes.update(c.processes())
            return any("serve" in p["command"].split() and p["parent"] == c.init() for p in processes.values())
        self.assertTrue(wait_for(there), processes)
        server, direct, _ = containers.own_processes(processes, c.init())
        child = {k: p for k, p in direct.items() if "trap" in p["command"]}
        self.assertEqual(len(child), 1, processes)
        c.kill_only(server)
        time.sleep(2)
        self.assertEqual((containers.running(child), c.alive()), (child, True))
        c.kill_only(child)
        self.assertTrue(c.alive())
        c.signal("SIGTERM")
        self.assertEqual(c.wait(10), 0)

    def test_a_limit_with_no_swap_kills_and_is_counted(self):
        script = "python3 -I -c \"$1\"; echo $? > /work/status; sleep 60"
        folder = self.shared()
        c = self.running(["sh", "-c", script, "sh", GREEDY], 1, mounts=[containers.bind(folder, "/work")],
                         memory=128, swap=False)
        self.assertEqual((c.cgroup("memory.max"), c.cgroup("memory.swap.max")), (str(128 << 20), "0"))
        self.assertTrue(wait_for(lambda: (folder / "status").exists(), 60), c.log())
        self.assertEqual((folder / "status").read_text().strip(), "137")
        self.assertGreaterEqual(c.killed_for_memory(), 1)
        self.assertTrue(c.alive(), "the limit killed the container's first process too")

    def test_a_kill_for_another_reason_is_not_counted(self):
        c = self.running(["sh", "-c", "sleep 61 & while :; do sleep 1 & wait $!; done"], 3, memory=128, swap=False)
        found = {k: p for k, p in c.processes().items() if p["command"] == "sleep 61"}
        c.kill_only(found)
        self.assertEqual(c.killed_for_memory(), 0)

    def watched(self, child, wait):
        """The processes a close watch saw started, of a container whose first process starts the
        program `child`, waits for it by `wait`, and goes on. None of them still runs."""
        script = ("import subprocess, sys, time\nsys.stdin.readline()\n"
                  f"p = subprocess.Popen({child!r})\n{wait}\ntime.sleep(60)")
        c = self.running(["python3", "-I", "-c", script], 1, piped=True)
        time.sleep(1)
        watch = containers.CloseWatch(c)
        self.addCleanup(watch.stop)
        self.assertEqual(watch.started(), {})
        c.proc.stdin.write(b"go\n")
        c.proc.stdin.flush()
        wait_for(watch.started, 10)
        time.sleep(2)
        self.assertEqual(watch.wait_gone(10), {})
        return watch.started()

    def test_a_close_watch_sees_a_zombie(self):
        # A child that ends at once, and is a zombie for a second. No server leaves one for so long.
        started = self.watched(["sh", "-c", "kill -9 $$"], "time.sleep(1); p.wait()")
        self.assertEqual(len(started), 1, started)

    def test_a_close_watch_sees_a_child_collected_at_once(self):
        # As a server collects its own (academia's tool.run): waiting for a second at a time, Python
        # looks for the child's end every 50 ms at most, so that its zombie is gone by then. The
        # child is a Python that does nothing but kill itself, the shortest that a process of
        # academia's could be (CloseWatch says how long it was found to last).
        started = self.watched(["python3", "-I", "-c", "import os; os.kill(os.getpid(), 9)"], "p.wait(timeout=1)")
        self.assertEqual(len(started), 1, started)

    def test_what_a_container_made_is_not_passed_over(self):
        folder = self.shared()
        self.run_in(["sh", "-c", "mkdir -m 700 /work/d && echo x > /work/d/f"], [containers.bind(folder, "/work")])
        with self.assertRaises(PermissionError):
            left.everything(folder)
        self.own(folder)
        self.assertEqual(left.everything(folder), {folder / "d", folder / "d" / "f"})

    def test_a_hard_link_between_a_servers_folders(self):
        folders = servers.Folders(self.shared())
        (folders.state / "a").write_text("x")
        state, files = folders.inside(folders.state), folders.inside(folders.files)
        ran = self.run_in(["ln", f"{state}/a", f"{files}/a"], [containers.bind(folders.top, servers.SERVED)])
        self.assertEqual(ran.status, 0, ran.said())
        self.assertTrue((folders.files / "a").samefile(folders.state / "a"))
        # Over two mounts of the same folders it cannot be made: the test would see none.
        ran = self.run_in(["ln", "/work/a", "/tmp/b"], [containers.bind(folders.state, "/work"),
                                                        containers.bind(folders.files, "/tmp")])
        self.assertNotEqual(ran.status, 0)

    def test_a_small_filesystem_and_a_mount_point_within_the_folders(self):
        folders, mounted = servers.Folders(self.shared()), self.shared()
        within = folders.work / "scratch" / "hf"
        within.mkdir(parents=True)
        state, at = folders.inside(folders.state), folders.inside(within)
        c = self.running(["sleep", "60"], 1, mounts=[containers.bind(folders.top, servers.SERVED),
                                                     containers.tmpfs(state, 64), containers.bind(mounted, at)])
        size, blocks = map(int, c.inside(["stat", "-f", "-c", "%S %b", state]).out.split())
        self.assertEqual(size * blocks, 64 << 20)
        points = [line.split()[4] for line in c.inside(["cat", "/proc/self/mountinfo"]).out.splitlines()]
        self.assertIn(at, points)
        ran = c.inside(["rmdir", at])
        self.assertNotEqual(ran.status, 0, "a mount point could be removed")
        self.assertTrue(within.is_dir())
        self.assertEqual(c.inside(["sh", "-c", "exit 7"]).status, 7)
        self.assertEqual([p.name for p in Path(self.root).iterdir() if p.name.startswith("academia")], ["academia-test"])


if __name__ == "__main__":
    unittest.main()

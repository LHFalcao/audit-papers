"""The policy of an agent session: default deny, and the few things that are allowed.

Every case is a tool call as a coding agent would make it. The policy is a pure
function, so nothing here starts a session.
"""

import os
import unittest
from pathlib import Path

from _util import temp_home

from auditpapers.session.policy import Decision, Policy

PLANNER, PROGRAMMER, REVIEWER = "agent:planner", "agent:programmer", "agent:reviewer"


class WithWorkspace(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.outside = Path(self._tmp.name).resolve()
        self.workspace = self.outside / "copy"
        for folder in ("analyses", "src/auditpapers/tools", "src/other", "tests", "docs"):
            (self.workspace / folder).mkdir(parents=True)
        (self.workspace / "README.md").write_text("readme", encoding="utf-8")
        (self.outside / "secret.txt").write_text("outside", encoding="utf-8")

    def decide(self, tool, tool_input=None, role=PROGRAMMER):
        decision = Policy(self.workspace, role).decide(tool, tool_input or {})
        self.assertIsInstance(decision, Decision)
        if decision.allowed:
            self.assertIsNone(decision.rule, (tool, tool_input))
        else:
            self.assertTrue(decision.rule.startswith("deny:"), (tool, tool_input))
        return decision

    def assertAllowed(self, tool, tool_input=None, role=PROGRAMMER):
        decision = self.decide(tool, tool_input, role)
        self.assertTrue(decision.allowed, (tool, tool_input, decision.rule))
        return decision

    def assertDenied(self, rule, tool, tool_input=None, role=PROGRAMMER):
        decision = self.decide(tool, tool_input, role)
        self.assertEqual((decision.allowed, decision.rule), (False, rule), (tool, tool_input))
        return decision


class Reading(WithWorkspace):
    def test_files_inside_the_working_copy_can_be_read_by_every_role(self):
        inside = ["README.md", "analyses/plan.md", "./docs/../README.md", "tests/test_x.py",
                  "src/auditpapers/tools/__init__.py", str(self.workspace / "README.md"),
                  "does/not/exist/yet.txt"]
        for role in (PLANNER, PROGRAMMER, REVIEWER):
            for path in inside:
                self.assertAllowed("Read", {"file_path": path}, role)
        self.assertEqual(self.assertAllowed("Read", {"file_path": "./docs/../README.md"}).paths,
                         ("README.md",))

    def test_nothing_outside_the_working_copy_can_be_read(self):
        outside = ["../secret.txt", "analyses/../../secret.txt", str(self.outside / "secret.txt"),
                   "/etc/passwd", "~/.ssh/id_rsa", "~", "\\\\server\\share\\file", "//server/share",
                   "README.md:hidden-stream", "analyses/a\x00b"]
        for path in outside:
            self.assertDenied("deny:outside-workspace", "Read", {"file_path": path})

    def test_a_link_inside_that_points_outside_is_outside(self):
        link = self.workspace / "analyses" / "shortcut"
        try:
            os.symlink(self.outside / "secret.txt", link)
        except (OSError, NotImplementedError):
            self.skipTest("this platform does not let the test create a symbolic link")
        self.assertDenied("deny:outside-workspace", "Read", {"file_path": "analyses/shortcut"})
        self.assertDenied("deny:outside-workspace", "Write", {"file_path": "analyses/shortcut"})

    def test_protected_places_are_closed_whatever_the_spelling(self):
        cases = {"deny:private": ["private/paper.pdf", "Private/x", "./private", "PRIVATE/a/b"],
                 "deny:evidence-store": ["var/auditpapers.sqlite", "var/bronze/sha256/ab/x.json",
                                         "VAR/runs/r1/predictions.parquet"],
                 "deny:notes": ["notes/DECISIONS.md", "Notes/HANDOFF.md"],
                 "deny:git-internals": [".git/config", ".git/HEAD", ".GIT/config"]}
        for rule, paths in cases.items():
            for path in paths:
                for tool, field in (("Read", "file_path"), ("Write", "file_path"),
                                    ("Edit", "file_path"), ("Grep", "path"), ("Glob", "path")):
                    self.assertDenied(rule, tool, {field: path, "pattern": "x"})

    def test_files_that_look_like_secrets_are_closed_wherever_they_are(self):
        for path in (".env", ".env.local", "analyses/.ENV", "docs/server.pem", "docs/tls.key",
                     "id_rsa", "analyses/id_ed25519.pub", "credentials.json", "docs/auth.json",
                     ".netrc", "analyses/.npmrc", "Credentials"):
            self.assertDenied("deny:secret-file", "Read", {"file_path": path})
        for path in ("docs/environment.md", "analyses/keys_of_the_table.py", "docs/author.json"):
            self.assertAllowed("Read", {"file_path": path})

    def test_a_padded_path_is_refused_by_the_rule_of_what_it_names(self):
        # session-P7: the name rules compare parts as written, so " private/x" passed them.
        # Were a path trimmed before it is opened, the hook would have allowed the file.
        for rule, path in (("deny:private", " private/probe.txt"),
                           ("deny:private", "\tprivate/probe.txt"),
                           ("deny:private", "private /probe.txt"),
                           ("deny:private", "\ufeffprivate/probe.txt"),
                           ("deny:secret-file", " .env"), ("deny:secret-file", ".env "),
                           ("deny:reference-code", " src/auditpapers/models/dlinear.py"),
                           ("deny:outside-workspace", " /etc/passwd"),
                           ("deny:outside-workspace", " ~/.ssh/id_rsa"),
                           ("deny:no-path", " analyses/plan.md"),
                           ("deny:no-path", "analyses/plan.md\r"),
                           ("deny:no-path", "analyses/\u200bplan.md"),
                           ("deny:no-path", "analyses/pl\x1ban.md")):
            self.assertDenied(rule, "Read", {"file_path": path})
        for rule, path in (("deny:read-only", " tests/test_core.py"),
                           ("deny:read-only", " protocols/p/protocol.yaml"),
                           ("deny:no-path", "analyses/model.py ")):
            self.assertDenied(rule, "Write", {"file_path": path})
        self.assertDenied("deny:private", "Grep", {"pattern": "x", "path": " private"})
        self.assertAllowed("Read", {"file_path": "analyses/my plan.md"})  # a blank inside a name

    def test_a_call_without_a_usable_path_is_refused(self):
        for tool_input in ({}, {"file_path": ""}, {"file_path": "   "}, {"file_path": None},
                           {"file_path": 7}, {"file_path": ["README.md"]}, {"path": "README.md"}):
            self.assertDenied("deny:no-path", "Read", tool_input)
        self.assertDenied("deny:no-path", "Read", "README.md")


class Searching(WithWorkspace):
    def test_a_search_starts_in_the_working_directory_unless_told_otherwise(self):
        self.assertEqual(self.assertAllowed("Glob", {"pattern": "**/*.py"}).paths, (".",))
        self.assertAllowed("Grep", {"pattern": "def .*\\(", "path": "src", "glob": "*.py"})
        self.assertAllowed("Grep", {"pattern": "../etc is only an expression here"})
        self.assertAllowed("Glob", {"pattern": "src/**/*.py"}, REVIEWER)

    def test_a_pattern_cannot_walk_out_or_name_a_protected_place(self):
        for pattern in ("../**", "/etc/*", "~/**", "src/../../*", "C:/Users/*", "..\\*"):
            self.assertDenied("deny:outside-workspace", "Glob", {"pattern": pattern})
            self.assertDenied("deny:outside-workspace", "Grep", {"pattern": "x", "glob": pattern})
        self.assertDenied("deny:private", "Glob", {"pattern": "private/**"})
        self.assertDenied("deny:evidence-store", "Glob", {"pattern": "var/*.sqlite"})
        self.assertDenied("deny:notes", "Grep", {"pattern": "x", "glob": "notes/**/*.md"})
        self.assertDenied("deny:git-internals", "Glob", {"pattern": "**", "path": ".git"})
        self.assertDenied("deny:private", "Glob", {"pattern": "private/**", "path": "."})

    def test_a_search_may_not_start_above_a_protected_name_at_any_depth_or_in_any_case(self):
        """Sweep S-128: a file of docs/notes/ could not be read, and `Grep path=docs` printed it."""
        (self.workspace / "docs" / "guide").mkdir(parents=True)
        (self.workspace / "analyses").mkdir(exist_ok=True)
        self.assertAllowed("Grep", {"pattern": "token", "path": "docs"})
        (self.workspace / "docs" / "guide" / "Notes").mkdir()
        self.assertDenied("deny:search-over-protected", "Grep", {"pattern": "token", "path": "docs"})
        self.assertDenied("deny:search-over-protected", "Glob", {"pattern": "docs/**"})
        self.assertDenied("deny:search-over-protected", "Grep", {"pattern": "token"})
        self.assertAllowed("Grep", {"pattern": "token", "path": "analyses"})

    def test_a_search_may_not_start_above_a_protected_directory_that_exists(self):
        self.assertAllowed("Grep", {"pattern": "token"})
        (self.workspace / "var").mkdir()
        self.assertDenied("deny:search-over-protected", "Grep", {"pattern": "token"})
        self.assertDenied("deny:search-over-protected", "Glob", {"pattern": "**/*"})
        self.assertDenied("deny:search-over-protected", "Grep", {"pattern": "x", "path": "."})
        self.assertAllowed("Grep", {"pattern": "token", "path": "src"})
        self.assertAllowed("Glob", {"pattern": "*.py", "path": "analyses"})
        self.assertAllowed("Read", {"file_path": "README.md"})

    def test_a_pattern_confined_to_a_plain_directory_starts_there(self):
        # Seen in a real session: Glob "analyses/**" with no path was refused as a search
        # over protected folders, although it could not leave `analyses/`.
        (self.workspace / "private").mkdir()
        self.assertAllowed("Glob", {"pattern": "analyses/**"})
        self.assertAllowed("Glob", {"pattern": "src/auditpapers/**/*.py", "path": "."})
        self.assertAllowed("Grep", {"pattern": "def ", "glob": "analyses/*.py"})
        self.assertAllowed("Glob", {"pattern": "analyses/plan.md"})
        for pattern in ("**/*.py", "*", "a*/**", "*/analyses/**"):
            self.assertDenied("deny:search-over-protected", "Glob", {"pattern": pattern})
        self.assertDenied("deny:private", "Glob", {"pattern": "private/**"})
        self.assertDenied("deny:outside-workspace", "Glob", {"pattern": "analyses/../**"})

    def test_every_pattern_of_a_grep_glob_says_where_the_search_goes(self):
        # session-P8: the harness gives a Grep glob to ripgrep as several patterns, split
        # at blanks and at commas outside braces. The first one confines nothing else.
        (self.workspace / "private").mkdir()
        for rule, glob in (("deny:private", "analyses/*.py,private/*"),
                           ("deny:private", "analyses/*.py private/*"),
                           ("deny:search-over-protected", "analyses/a.py,**/*.py"),
                           ("deny:search-over-protected", "analyses/a.py\t**/*.py"),
                           ("deny:reference-code", "analyses/*.md,src/auditpapers/models/*.py"),
                           ("deny:reference-code", "analyses/x src/auditpapers/models/*.py"),
                           ("deny:outside-workspace", "analyses/*.py ../x/*"),
                           ("deny:search-over-protected", "{analyses,private}/*")):
            self.assertDenied(rule, "Grep", {"pattern": ".", "glob": glob})
        found = self.assertAllowed("Grep", {"pattern": ".", "glob": "analyses/*.py,docs/*.md"})
        self.assertEqual(sorted(found.paths), [".", "analyses", "docs"])
        for glob in ("analyses/*.{py,md} docs/*.txt", "analyses/*.py,!analyses/x.py", " analyses/*"):
            self.assertAllowed("Grep", {"pattern": ".", "glob": glob})
        self.assertDenied("deny:search-over-protected", "Grep", {"pattern": ".", "glob": "!a,!b"})


class SeenFromAContainer(WithWorkspace):
    """The session sees its working copy as /work; this code sees it somewhere else."""

    def decide(self, tool, tool_input=None, role=PROGRAMMER):
        decision = Policy(self.workspace, role, seen_as="/work").decide(tool, tool_input or {})
        self.assertEqual(decision.allowed, decision.rule is None)
        return decision

    def test_a_path_under_the_session_s_own_view_is_inside(self):
        for path in ("/work/README.md", "/work/analyses/plan.md", "README.md",
                     "analyses/../README.md", "/work"):
            self.assertAllowed("Read", {"file_path": path})
        self.assertEqual(self.assertAllowed("Read", {"file_path": "/work/README.md"}).paths,
                         ("README.md",))
        self.assertAllowed("Write", {"file_path": "/work/analyses/new.py"})
        self.assertAllowed("Bash", {"command": "ls -la /work/src"})
        self.assertAllowed("Bash", {"command": "git diff HEAD~1 -- /work/analyses"})
        self.assertAllowed("Glob", {"pattern": "/work/analyses/**"})

    def test_any_other_absolute_path_is_outside_whatever_it_is_on_this_machine(self):
        for path in ("/etc/passwd", "/workspace/x", "/work-other/x", "/", "/var/agent/.claude/x",
                     "/work/../etc/passwd", "~/x"):
            self.assertDenied("deny:outside-workspace", "Read", {"file_path": path})
        self.assertDenied("deny:outside-workspace", "Bash", {"command": "ls /etc"})
        self.assertDenied("deny:outside-workspace", "Glob", {"pattern": "/etc/**"})

    def test_the_same_names_are_protected_under_that_view(self):
        self.assertDenied("deny:private", "Read", {"file_path": "/work/private/paper.pdf"})
        self.assertDenied("deny:evidence-store", "Bash", {"command": "ls /work/var"})
        self.assertDenied("deny:read-only", "Write", {"file_path": "/work/tests/test_x.py"})
        self.assertDenied("deny:secret-file", "Read", {"file_path": "/work/.env"})
        (self.workspace / "private").mkdir()
        self.assertDenied("deny:search-over-protected", "Glob", {"pattern": "**", "path": "/work"})
        self.assertDenied("deny:search-over-protected", "Grep", {"pattern": "x", "path": "/work"})
        self.assertAllowed("Grep", {"pattern": "x", "path": "/work/src"})

    def test_a_grep_glob_naming_one_file_starts_at_that_file_under_that_view(self):
        """Final review R-0942: the file a literal Grep glob names was looked for at '/work/...' on this machine, so the search was taken to start at the given path and a shielded folder beside the file refused it."""
        (self.workspace / "analyses" / "sub").mkdir()
        (self.workspace / "analyses" / "sub" / "a.py").write_text("x\n", encoding="utf-8")
        (self.workspace / "analyses" / "notes").mkdir()
        self.assertAllowed("Grep", {"pattern": "x", "path": "/work/analyses", "glob": "sub/a.py"})
        self.assertAllowed("Grep", {"pattern": "x", "path": "analyses", "glob": "sub/a.py"})
        self.assertDenied("deny:search-over-protected", "Grep",
                          {"pattern": "x", "path": "/work/analyses", "glob": "sub/b.py"})
        self.assertDenied("deny:outside-workspace", "Grep",
                          {"pattern": "x", "path": "/elsewhere", "glob": "sub/a.py"})


class Writing(WithWorkspace):
    def test_only_the_programmer_writes_and_only_in_its_working_copy(self):
        for tool in ("Write", "Edit", "MultiEdit"):
            self.assertAllowed(tool, {"file_path": "analyses/experiment.py"})
            self.assertAllowed(tool, {"file_path": "src/other/module.py"})
            self.assertAllowed(tool, {"file_path": "new_folder/new_file.md"})
            for role in (PLANNER, REVIEWER, "agent:librarian", "agent:unknown"):
                self.assertDenied("deny:role-writes", tool, {"file_path": "analyses/x.py"}, role)
            self.assertDenied("deny:outside-workspace", tool, {"file_path": "../x.py"})
        self.assertAllowed("NotebookEdit", {"notebook_path": "analyses/explore.ipynb"})
        self.assertDenied("deny:no-path", "NotebookEdit", {"file_path": "analyses/explore.ipynb"})

    def test_what_checks_the_work_cannot_be_edited_by_the_one_being_checked(self):
        read_only = ["tests/test_core.py", "tests/new_test.py", "Tests/x.py",
                     "src/auditpapers/metrics.py", "src/auditpapers/tools/experiment.py",
                     "benchmarks/reviewer_v0/cases/a.py",
                     "protocols/dlinear-etth1-h96/protocol.yaml",
                     ".claude/settings.json", ".claude/hooks/pre.py", ".codex/config.toml",
                     ".github/workflows/ci.yml", "skills/auditpapers/SKILL.md", "pyproject.toml",
                     "uv.lock", "AGENTS.md", "agents.md", "CLAUDE.md", "SECURITY.md", "Dockerfile",
                     ".gitignore", ".mcp.json", "budget.yaml"]
        for path in read_only:
            self.assertDenied("deny:read-only", "Write", {"file_path": path})
            self.assertDenied("deny:read-only", "Edit", {"file_path": path})
            self.assertAllowed("Read", {"file_path": path})
        for path in ("src/auditpapers_extra/x.py", "testsuite/x.py", "docs/agents-notes.md",
                     "analyses/auditpapers/x.py"):
            self.assertAllowed("Write", {"file_path": path})

    def test_protected_and_read_only_names_count_at_any_depth(self):
        for path in ("analyses/tests/test_x.py", "docs/AGENTS.md", "vendor/src/auditpapers/x.py",
                     "analyses/.claude/settings.json", "analyses/sub/pyproject.toml"):
            self.assertDenied("deny:read-only", "Write", {"file_path": path})
            self.assertAllowed("Read", {"file_path": path})
        for rule, path in (("deny:private", "analyses/private/x.pdf"),
                           ("deny:evidence-store", "src/other/var/db.sqlite"),
                           ("deny:notes", "docs/notes/plan.md"),
                           ("deny:git-internals", "vendor/lib/.git/config")):
            self.assertDenied(rule, "Read", {"file_path": path})
            self.assertDenied(rule, "Write", {"file_path": path})


class Commands(WithWorkspace):
    def bash(self, command):
        return {"command": command}

    def test_a_short_list_of_read_only_commands_is_allowed(self):
        for command in ("pwd", "ls", "ls -la", "ls -1 src analyses", "git status",
                        "git status --short", "git diff", "git diff --stat HEAD~2",
                        "git diff main..dev", "git diff main...dev -- src analyses",
                        "git log -5 --oneline", "git log -p --follow README.md",
                        "git show HEAD:README.md", "git show --stat HEAD^", "git rev-parse HEAD",
                        "git branch", "git branch --show-current", "git branch -a",
                        "  git   status  "):
            self.assertAllowed("Bash", self.bash(command))
        shown = self.assertAllowed("Bash", self.bash("ls -l src analyses"))
        self.assertEqual(shown.paths, ("src", "analyses"))

    def test_anything_with_shell_syntax_is_refused_before_it_is_read(self):
        for command in ("git status; rm -rf .", "git status && curl example.org",
                        "git log | head", "git diff > out.txt", "ls < in", "ls $(whoami)",
                        "ls `whoami`", "git status\nrm x", "ls 'a b'", 'ls "a"', "ls *.py",
                        "ls ?", "ls [a]", "ls {a,b}", "ls a\\ b", "git status #x", "ls !x",
                        "FOO=1 ls ~", "git log --format=%H"):
            self.assertDenied("deny:shell-syntax", "Bash", self.bash(command))

    def test_every_other_program_is_refused(self):
        for command in ("python script.py", "python -c pass", "python3 -m pytest", "pytest",
                        "pip install requests", "uv run pytest", "node x.js", "bash x.sh", "sh",
                        "powershell", "cmd", "curl example.org", "wget example.org",
                        "ssh host", "scp a b", "rm README.md", "mv a b", "cp a b", "cat README.md",
                        "chmod 777 x", "touch x", "mkdir x", "env", "printenv", "whoami",
                        "docker run x", "sqlite3 var/auditpapers.sqlite", "auditpapers status",
                        "pwd -P", "git", "GIT status"):
            self.assertDenied("deny:shell", "Bash", self.bash(command))

    def test_git_may_look_and_may_not_touch_or_talk(self):
        for command in ("git push", "git push origin main", "git pull", "git fetch", "git clone x",
                        "git commit -m x", "git add .", "git checkout main", "git switch main",
                        "git reset --hard", "git clean -fd", "git stash", "git merge dev",
                        "git rebase main", "git config user.name x", "git remote -v",
                        "git remote add x y", "git tag v1", "git worktree add x",
                        "git branch new-branch", "git branch -D main", "git branch -m a b",
                        "git -c core.pager=x status", "git -C .. status",
                        "git diff --no-index a b", "git log --output=x", "git diff -o x",
                        "git show --ext-diff", "git log --textconv", "git status --git-dir=x",
                        "git diff --work-tree=..", "git log --exec=x"):
            self.assertDenied("deny:shell", "Bash", self.bash(command))

    def test_a_command_cannot_reach_what_a_read_cannot(self):
        for rule, command in (
                ("deny:outside-workspace", "ls .."), ("deny:outside-workspace", "ls /etc"),
                ("deny:outside-workspace", "ls src/../.."),
                ("deny:outside-workspace", "git diff ../x"),
                ("deny:outside-workspace", "git log -- /etc/passwd"),
                ("deny:outside-workspace", "git show HEAD:../x"),
                ("deny:outside-workspace", "git show HEAD:.."),
                ("deny:outside-workspace", "ls ../"),
                ("deny:outside-workspace", "git diff main..dev -- .."),
                ("deny:private", "ls private"), ("deny:private", "ls -la private/papers"),
                ("deny:private", "git show HEAD:private/x.pdf"),
                ("deny:private", "git diff main..dev -- private"),
                ("deny:evidence-store", "ls var"), ("deny:evidence-store", "git log -- var/runs"),
                ("deny:notes", "git show main:notes/HANDOFF.md"),
                ("deny:git-internals", "ls .git"), ("deny:secret-file", "git show HEAD:.env"),
                ("deny:secret-file", "ls docs/server.pem")):
            self.assertDenied(rule, "Bash", self.bash(command))

    def test_only_the_programmer_has_a_shell_and_an_empty_command_is_no_command(self):
        for role in (PLANNER, REVIEWER):
            self.assertDenied("deny:role-shell", "Bash", self.bash("git status"), role)
        for tool_input in ({}, {"command": ""}, {"command": "   "}, {"command": None},
                           {"command": ["git", "status"]}):
            self.assertDenied("deny:shell", "Bash", tool_input)


class OtherTools(WithWorkspace):
    def test_the_project_s_tools_pass_and_are_recorded_by_the_tool_layer(self):
        for role in (PLANNER, PROGRAMMER, REVIEWER):
            decision = self.assertAllowed("mcp__auditpapers__store_get",
                                          {"table": "metric", "id": "x"}, role)
            self.assertFalse(decision.record)
        self.assertTrue(self.assertAllowed("Read", {"file_path": "README.md"}).record)

    def test_other_servers_the_network_and_subagents_are_closed(self):
        self.assertDenied("deny:foreign-mcp", "mcp__github__create_issue", {"title": "x"})
        self.assertDenied("deny:foreign-mcp", "mcp__auditpapers", {})
        self.assertDenied("deny:foreign-mcp", "mcp__auditpapers_evil__store_get", {})
        self.assertDenied("deny:network", "WebFetch", {"url": "https://example.org"})
        self.assertDenied("deny:network", "WebSearch", {"query": "x"})
        self.assertDenied("deny:subagent", "Task", {"prompt": "do it"})
        self.assertDenied("deny:subagent", "Agent", {"prompt": "do it"})
        self.assertDenied("deny:subagent", "Workflow", {"script": "export const meta = {}"})

    def test_the_harness_may_be_asked_to_load_the_project_s_tools_and_no_others(self):
        # Seen in the first real sessions: Claude Code keeps MCP tools out of the model's
        # context until they are asked for by name through ToolSearch.
        for query in ("select:mcp__auditpapers__project_status",
                      "select:mcp__auditpapers__project_status,mcp__auditpapers__store_list",
                      "select: mcp__auditpapers__store_get , mcp__auditpapers__stats_dm"):
            for role in (PLANNER, PROGRAMMER, REVIEWER):
                self.assertAllowed("ToolSearch", {"query": query, "max_results": 5}, role)
        for query in ("select:WebFetch", "select:Bash", "select:Write",
                      "select:mcp__auditpapers__store_get,WebFetch", "select:mcp__github__x",
                      "select:mcp__auditpapers__", "select:", "select:,",
                      "bash shell powershell command execute", "mcp__auditpapers__store_get",
                      "", None, 7, ["select:mcp__auditpapers__store_get"]):
            self.assertDenied("deny:tool-search", "ToolSearch", {"query": query})
        self.assertDenied("deny:tool-search", "ToolSearch", {})
        self.assertAllowed("WaitForMcpServers", {})

    def test_a_tool_the_policy_does_not_know_is_refused(self):
        for tool in ("KillShell", "Monitor", "ExitPlanMode", "bash", "read", "", None, 7,
                     "Read ", "SomethingNew"):
            self.assertDenied("deny:unknown-tool", tool, {"file_path": "README.md"})
        self.assertAllowed("TodoWrite", {"todos": []})

    def test_deciding_touches_nothing(self):
        before = sorted(str(p) for p in self.outside.rglob("*"))
        for tool, tool_input in (("Write", {"file_path": "analyses/new.py", "content": "x"}),
                                 ("Read", {"file_path": "../secret.txt"}),
                                 ("Bash", {"command": "ls src"}), ("Glob", {"pattern": "**"})):
            self.decide(tool, tool_input)
        self.assertEqual(sorted(str(p) for p in self.outside.rglob("*")), before)


class ReferenceCode(unittest.TestCase):
    """The project's own models are not to be read by an agent asked to write one."""

    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name).resolve()
        (self.workspace / "src" / "auditpapers" / "models").mkdir(parents=True)
        (self.workspace / "analyses" / "agents").mkdir(parents=True)

    def decide(self, tool, tool_input, role="agent:programmer"):
        return Policy(self.workspace, role).decide(tool, tool_input)

    def test_the_project_s_models_cannot_be_read_by_any_agent_role(self):
        for role in ("agent:programmer", "agent:reviewer", "agent:planner"):
            for path in ("src/auditpapers/models/dlinear.py", "src/auditpapers/models/"):
                found = self.decide("Read", {"file_path": path}, role)
                self.assertEqual((found.allowed, found.rule), (False, "deny:reference-code"))
        found = self.decide("Bash", {"command": "git show HEAD:src/auditpapers/models/dlinear.py"})
        self.assertFalse(found.allowed)

    def test_a_search_cannot_start_above_them_or_inside_them(self):
        for tool_input in ({"pattern": "class DLinear"}, {"pattern": "x", "glob": "**/*.py"},
                           {"pattern": "x", "path": "src"},
                           {"pattern": "x", "path": "src/auditpapers"}):
            self.assertFalse(self.decide("Grep", tool_input).allowed, tool_input)
        self.assertFalse(self.decide("Glob", {"pattern": "src/auditpapers/models/*"}).allowed)
        self.assertFalse(self.decide("Glob", {"pattern": "**/*.py"}).allowed)

    def test_an_exclusion_does_not_confine_a_search(self):
        # "!dir/**" is what a search leaves out, not where it starts.
        for glob in ("!src/auditpapers/models/**", "!nothing/**", " !analyses/**", "!*.md"):
            found = self.decide("Grep", {"pattern": "class DLinear", "glob": glob})
            self.assertEqual((found.allowed, found.rule),
                             (False, "deny:search-over-protected"), glob)
        self.assertFalse(self.decide("Glob", {"pattern": "!analyses/**"}).allowed)
        inside = self.decide("Grep", {"pattern": "x", "path": "analyses", "glob": "!*.md"})
        self.assertTrue(inside.allowed)

    def test_a_recursive_listing_is_a_search_and_starts_where_a_search_may(self):
        # session-P10: `ls -R` printed the names a Glob from the same place may not.
        (self.workspace / ".git" / "objects").mkdir(parents=True)
        for command in ("ls -R", "ls -aR", "ls -R src", "ls -lR .", "ls -Ra src/auditpapers",
                        "ls -R analyses src", "ls -R -- src"):
            found = self.decide("Bash", {"command": command})
            self.assertEqual((found.allowed, found.rule),
                             (False, "deny:search-over-protected"), command)
        for command in ("ls -R analyses", "ls -aR analyses/agents", "ls -la src", "ls -a"):
            self.assertTrue(self.decide("Bash", {"command": command}).allowed, command)
        # A copy without the reference still has its history, which a listing of hidden
        # names would show.
        (self.workspace / "src" / "auditpapers" / "models").rmdir()
        for command in ("ls -aR", "ls -AR .", "ls -R -a"):
            found = self.decide("Bash", {"command": command})
            self.assertEqual((found.allowed, found.rule),
                             (False, "deny:search-over-protected"), command)
        for command in ("ls -R", "ls -R src", "ls -aR src"):
            self.assertTrue(self.decide("Bash", {"command": command}).allowed, command)

    def test_the_harness_and_the_agent_s_own_folder_stay_readable(self):
        for path in ("src/auditpapers/agentjob.py", "AGENTS.md", "analyses/agents/model.py"):
            self.assertTrue(self.decide("Read", {"file_path": path}).allowed, path)
        self.assertTrue(self.decide("Grep", {"pattern": "x", "path": "analyses"}).allowed)
        self.assertTrue(self.decide("Glob", {"pattern": "analyses/**/*.py"}).allowed)
        self.assertTrue(self.decide(
            "Write", {"file_path": "analyses/agents/model.py", "content": "x"}).allowed)
        # A folder of the agent's own that happens to be called "models" is not the reference.
        self.assertTrue(self.decide("Read", {"file_path": "analyses/agents/models/a.py"}).allowed)


if __name__ == "__main__":
    unittest.main()

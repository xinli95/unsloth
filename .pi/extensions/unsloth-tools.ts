import { exec } from "child_process";
import { promisify } from "util";
import { Type } from "typebox";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";

const execAsync = promisify(exec);

const MAX_OUTPUT_LINES = 500;
const MAX_OUTPUT_BYTES = 40_000;

function truncate(output: string): string {
  const lines = output.split("\n");
  if (lines.length > MAX_OUTPUT_LINES) {
    const dropped = lines.length - MAX_OUTPUT_LINES;
    return lines.slice(0, MAX_OUTPUT_LINES).join("\n") + `\n... (${dropped} more lines truncated)`;
  }
  if (Buffer.byteLength(output) > MAX_OUTPUT_BYTES) {
    return output.slice(0, MAX_OUTPUT_BYTES) + "\n... (output truncated)";
  }
  return output;
}

export default function (pi: ExtensionAPI) {
  // ── Tool: run_unsloth_tests ───────────────────────────────────────────────
  pi.registerTool({
    name: "run_unsloth_tests",
    description:
      "Run the unsloth test suite. Can target all tests, only Python tests, only shell tests, or a specific test file/pattern.",
    parameters: Type.Object({
      target: Type.Union(
        [
          Type.Literal("all"),
          Type.Literal("python"),
          Type.Literal("sh"),
          Type.String({ description: "Relative path to a specific test file, e.g. tests/python/test_install_python_stack.py" }),
        ],
        { description: "Which tests to run: 'all', 'python', 'sh', or a specific file path" }
      ),
      filter: Type.Optional(
        Type.String({ description: "Pytest -k expression to filter test names, e.g. 'test_cuda or test_install'" })
      ),
      verbose: Type.Optional(Type.Boolean({ description: "Pass -v to pytest for verbose output (default: true)" })),
    }),

    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const cwd = ctx.cwd;
      const verbose = params.verbose !== false;
      const vFlag = verbose ? "-v" : "";
      const kFlag = params.filter ? `-k "${params.filter}"` : "";

      let cmd: string;

      if (params.target === "all") {
        cmd = `sh tests/run_all.sh`;
      } else if (params.target === "python") {
        cmd = `python -m pytest tests/python/ ${vFlag} ${kFlag}`.trim();
      } else if (params.target === "sh") {
        cmd = [
          "sh tests/sh/test_get_torch_index_url.sh",
          "sh tests/sh/test_mac_intel_compat.sh",
          "sh tests/sh/test_torch_constraint.sh",
        ].join(" && ");
      } else {
        // specific file or pattern
        const file = params.target;
        cmd = `python -m pytest ${file} ${vFlag} ${kFlag}`.trim();
      }

      onUpdate?.({
        content: [{ type: "text", text: `Running: ${cmd}\n` }],
      });

      try {
        const { stdout, stderr } = await execAsync(cmd, {
          cwd,
          signal: signal ?? undefined,
          timeout: 120_000,
        });

        const combined = [stdout, stderr].filter(Boolean).join("\n").trim();
        const output = truncate(combined || "(no output)");
        const passed = !stderr?.includes("FAILED") && !stderr?.includes("error");

        return {
          content: [{ type: "text", text: output }],
          details: { cmd, passed, target: params.target },
        };
      } catch (err: any) {
        const msg = truncate(err.stdout ?? err.stderr ?? err.message ?? String(err));
        return {
          content: [{ type: "text", text: `Tests failed:\n${msg}` }],
          details: { cmd, passed: false, target: params.target },
        };
      }
    },

    renderCall(args, theme) {
      const { Text } = require("@mariozechner/pi-tui");
      const label = args.filter ? `${args.target} -k "${args.filter}"` : String(args.target);
      return new Text(theme.fg("accent", `run_unsloth_tests ${label}`), 0, 0);
    },
  });

  // ── Tool: check_unsloth_env ───────────────────────────────────────────────
  pi.registerTool({
    name: "check_unsloth_env",
    description:
      "Check the Python environment for unsloth development: Python version, key packages (torch, transformers, peft, trl), and CUDA availability.",
    parameters: Type.Object({
      deep: Type.Optional(
        Type.Boolean({ description: "If true, also collect-only pytest to verify test discovery (default: false)" })
      ),
    }),

    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const cwd = ctx.cwd;

      onUpdate?.({ content: [{ type: "text", text: "Checking environment...\n" }] });

      const checks = [
        `python --version`,
        `python -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"`,
        `python -c "import transformers; print('transformers:', transformers.__version__)"`,
        `python -c "import peft; print('peft:', peft.__version__)"`,
        `python -c "import trl; print('trl:', trl.__version__)"`,
        `python -c "import unsloth; print('unsloth:', unsloth.__version__)" 2>/dev/null || echo "unsloth: not installed (dev mode)"`,
      ];

      if (params.deep) {
        checks.push(`python -m pytest --collect-only tests/python/ -q 2>&1 | tail -5`);
      }

      const results: string[] = [];

      for (const cmd of checks) {
        try {
          const { stdout, stderr } = await execAsync(cmd, {
            cwd,
            signal: signal ?? undefined,
            timeout: 15_000,
          });
          results.push((stdout || stderr).trim());
        } catch (err: any) {
          results.push(`[error] ${cmd}: ${err.message}`);
        }
      }

      const output = results.join("\n");

      return {
        content: [{ type: "text", text: output }],
        details: { deep: !!params.deep },
      };
    },

    renderCall(_args, theme) {
      const { Text } = require("@mariozechner/pi-tui");
      return new Text(theme.fg("accent", "check_unsloth_env"), 0, 0);
    },
  });

  // ── Slash command: /unsloth-tests ─────────────────────────────────────────
  pi.registerCommand("unsloth-tests", {
    description: "Run all unsloth tests (sh tests/run_all.sh)",
    handler: async (_args, ctx) => {
      ctx.ui.notify("Starting all unsloth tests…", "info");
      try {
        const { stdout, stderr } = await execAsync("sh tests/run_all.sh", {
          cwd: ctx.cwd,
          timeout: 120_000,
        });
        const out = truncate([stdout, stderr].filter(Boolean).join("\n").trim());
        ctx.ui.notify(out.includes("All tests passed") ? "All tests passed ✓" : "Tests finished (check output)", "info");
      } catch (err: any) {
        const msg = truncate(err.stdout ?? err.stderr ?? err.message ?? String(err));
        ctx.ui.notify(`Tests failed:\n${msg.slice(0, 200)}`, "error");
      }
    },
  });

  // ── Inject unsloth context into system prompt ─────────────────────────────
  pi.on("before_agent_start", async (event) => {
    const injection = `
## Active Project: Unsloth
- Python ML training library (accelerates LLM fine-tuning with Triton kernels)
- Run tests with the \`run_unsloth_tests\` tool or \`/unsloth-tests\` command
- Check environment with the \`check_unsloth_env\` tool
- Test suite: \`tests/python/\` (pytest) and \`tests/sh/\` (shell scripts)
- Core source: \`unsloth/\`, CLI: \`unsloth_cli/\`
`;
    return { systemPrompt: event.systemPrompt + injection };
  });
}

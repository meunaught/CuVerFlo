# The images the agents run in. One base, the same for every agent; each agent's image adds that
# agent program at a pinned version and nothing else.
#
#   ./study images          builds a4-base, a4-claude-code:<v>, a4-codex:<v>, a4-antigravity:<date>
#
# The base holds a shell, the usual text tools, git, curl and Node.js (two of the agent programs are
# Node packages, so all three get it). It holds no Rust, no Verus and no Python: an agent checks its
# work only through ./verify. Agents run as the user `agent` (uid 1000), never as root.

FROM node:22-bookworm-slim AS base
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git ripgrep less procps patch diffutils findutils gawk sed grep jq \
 && rm -rf /var/lib/apt/lists/* \
 && usermod -l agent -d /home/agent -m node && groupmod -n agent node
ENV HOME=/home/agent LANG=C.UTF-8
WORKDIR /work

FROM base AS claude-code
ARG CLAUDE_CODE_VERSION
RUN npm install -g --no-fund --no-audit @anthropic-ai/claude-code@${CLAUDE_CODE_VERSION} && npm cache clean --force
USER agent

FROM base AS codex
ARG CODEX_VERSION
RUN npm install -g --no-fund --no-audit @openai/codex@${CODEX_VERSION} && npm cache clean --force
USER agent

# Antigravity's installer has no documented way to ask for a version: the image is named by the day
# it was built, and every run records what `agy --version` prints.
FROM base AS antigravity
RUN mkdir -p /opt/agy && HOME=/opt/agy bash -c 'curl -fsSL https://antigravity.google/cli/install.sh | bash -s -- --dir /usr/local/bin' \
 && chmod -R a+rX /opt/agy /usr/local/bin
USER agent

FROM base AS probe
USER agent

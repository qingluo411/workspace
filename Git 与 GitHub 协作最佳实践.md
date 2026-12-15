# Git 与 GitHub 协作最佳实践

> 适用范围：日常开发、Issue 管理、代码提交、Pull Request 评审，以及 Codex、Claude Code 等 Agent 的 Git 自动化操作。

---

## 1. 分支命名规范

### 1.1 要求格式

除部分长期开发分支外都必须按照下列命名规则命名

```text
<花名>_<type>_<issue-number>_<date>

```

示例：

```text
heixiao_fix_4321_260914

```

字段说明：

| 字段 | 说明 | 示例 |
| --- | --- | --- |
| 花名 | 提交人的团队花名，使用小写 | `heixiao` |
| type | 工作类型 | `feat`、`bug`、`fix`、`docs` |
| issue-number | GitHub Issue 编号，只写数字 | `4321` |
| date | 创建分支日期，格式为 `YYMMDD` | `260914` |

推荐的 `type`：`feat`、`bug`、`fix`、`refactor`、`docs`、`test`、`chore`。

### 1.2 使用要求

1.  从最新的默认分支创建工作分支。

2.  一个 Issue 对应一个主要工作分支。

3.  不直接在 `main`、`master` 等受保护分支开发。

4.  分支名只使用小写字母、数字和下划线，避免空格、中文和特殊符号。

5.  Issue 编号必须与实际关联的 Issue 一致。

6.  每日必须rebase主分支后再进行开发，检查不用的分支进行删除


---

## 2. Commit Message 规范

### 2.1 格式

```text
<type>: #<issue-number> <short English description>

```

描述使用简短、明确的英文动词短语；Issue 编号后使用空格。

示例：

```text
fix: #4321 resolve scheduler crash
feat: #4388 add bf16 kernel benchmark
docs: #4401 update deployment guide

```

推荐类型：`feat`、`fix`、`docs`、`style`、`refactor`、`perf`、`test`、`chore`。

### 2.2 编写原则

*   使用动词开头，说明完成了什么。

*   首行建议不超过 72 个字符。

*   一个提交只表达一个完整意图。

*   正文说明背景、实现方式和测试结果。

*   修复 Review 意见时，优先 amend 或按仓库规则 squash，避免产生大量无意义提交。


---

## 3. Issue 提交规范

因sprint开发为两周，issue类型除roadmap，未来开发feature，大project外，都应该以两周解决为目标

Issue 标题建议使用以下格式：

```text
[Bug] <模块或功能>：<可观察的问题>
[Feature] <模块或功能>：<要新增的能力>

```

Issue 必须让不了解上下文的同事也能理解，并且能够复现或验收。日志、截图和配置中的密码、Token、内网地址等敏感信息必须脱敏。

### 3.1 Issue 模板

模板入口：

*   Arsenal： [Bug](https://github.com/ChipLTech/arsenal/blob/main/.github/ISSUE_TEMPLATE/bug_report.md)、[Feature](https://github.com/ChipLTech/arsenal/blob/main/.github/ISSUE_TEMPLATE/feature_request.md)、[Quarterly Roadmap](https://github.com/ChipLTech/arsenal/blob/main/.github/ISSUE_TEMPLATE/quarterly-roadmap.md)

*   Skills 通用模板：请查看 [git-workflow README](https://github.com/ChipLTech/skills/blob/main/skills/engineering/git-workflow/README.md) 中的安装与调用说明。


以下仅列出 Issue 必须覆盖的信息：

*   类型：Bug 或 Feature

*   背景、影响范围和相关链接

*   Bug：环境、复现步骤、期望/实际结果、日志或最小复现

*   Feature：用户故事、目标/非目标、可测试验收标准、兼容性要求

*   实现线索、依赖、完成定义


### 3.2 将模板应用到指定仓库

将模板文件提交到目标仓库的 `.github/ISSUE_TEMPLATE/` 目录即可生效：

```bash
mkdir -p .github/ISSUE_TEMPLATE
cp /path/to/issue-template.md .github/ISSUE_TEMPLATE/blank.md
git add .github/ISSUE_TEMPLATE/blank.md
git commit -m "chore: add issue template"
git push

```

建议为 Bug 和 Feature 分别创建模板，例如 `.github/ISSUE_TEMPLATE/bug_report.md` 和 `feature_request.md`。文件开头可增加 GitHub front matter：

```yaml
---
name: Bug report
about: 报告可复现的问题
title: "[Bug] "
labels: bug
assignees: ''
---

```

也可以在 GitHub 网页进入「Settings → General → Features → Issues → Set up templates」生成模板。模板进入默认分支后，使用以下命令创建 Issue：

```bash
gh issue create --repo OWNER/REPO --template bug_report.md

```

举例：

不允许的issue提交：

只有一个title，没有任何详细信息

![image.png](https://alidocs.oss-cn-zhangjiakou.aliyuncs.com/res/Q35O85pdLA9Lyl9V/img/dfd1552c-f32f-472a-be52-dd848c8ca3f9.png)

好的issue提交：

包含背景，需求，验收标准等详细信息，参看[https://github.com/ChipLTech/arsenal/issues/1697](https://github.com/ChipLTech/arsenal/issues/1697)

![image.png](https://alidocs.oss-cn-zhangjiakou.aliyuncs.com/res/Q35O85pdLA9Lyl9V/img/5ea7dd01-2529-461f-94e7-82289ef4358e.png)

![image.png](https://alidocs.oss-cn-zhangjiakou.aliyuncs.com/res/Q35O85pdLA9Lyl9V/img/b1ab1099-2f60-4adf-809f-2bea37ff01d2.png)

注意⚠️

*   每季度末应当由各组leader或各仓负责人审核清理本仓的过期和不规范的issue以及branch

*   PR应当以close issue为目标，不应当反复用同一个issue提PR

*   大提交应当拆分为多笔PR和多个issue针对小功能写清楚详细实现


---

## 4. Pull Request 规范

每笔 PR 只解决一个 Issue，便于范围控制、验证和 Review。PR 标题和 Body 应关联对应 Issue；跨仓库依赖或分支信息按目标仓库现有模板填写。模板入口见各目标仓库的 `.github/PULL_REQUEST_TEMPLATE.md`。

---

## 5. 配置与使用 GitHub CLI（gh）

### 5.1 安装与登录

```bash
# Ubuntu / Debian
sudo apt update
sudo apt install gh

# macOS
brew install gh

# 登录
 gh auth login

# 验证
 gh auth status
 gh api user

```

登录时选择 GitHub.com、HTTPS 和浏览器认证。需要操作私有仓库时，Token 至少需要目标仓库的 `repo` 权限。Token 不得写入仓库、脚本或聊天记录。

### 5.2 常用命令

```bash
gh issue list
gh issue create --repo OWNER/REPO --template bug_report.md
gh pr create --fill
gh pr view <number>
gh repo view --json nameWithOwner,defaultBranchRef

```
---

## 6. Codex Skill 与 gh 使用(强烈推荐)

将 Skills 主线中的 [`git-workflow/SKILL.md`](https://github.com/ChipLTech/skills/blob/main/skills/engineering/git-workflow/SKILL.md) 放入 Codex skills 目录：

```text
$CODEX_HOME/skills/engineering/git-workflow/SKILL.md

```

重启 Codex 后，涉及 Issue、分支、Commit 或推送的任务即可自动使用该 skill；也可在提示词中写 `$git-workflow`。确保 `gh auth status` 已登录，Codex 就可以直接调用 `gh issue create`、`gh issue view`、`gh pr view` 等命令完成 GitHub 操作。

Skill 使用说明：[`git-workflow/README.md`](https://github.com/ChipLTech/skills/blob/main/skills/engineering/git-workflow/README.md)。

---

## 7. 推送前检查清单

```bash
git status --short
git diff --check origin/<default-branch>...HEAD
git rev-list --count origin/<default-branch>..HEAD
git log -1 --pretty=%s

```

推送前确认：

*   当前分支不是默认分支。

*   分支名、Issue 编号和 Commit Message 相互一致。

*   一笔 PR 只对应一个 Issue。

*   只包含本次 Issue 的改动。

*   相关测试和检查已通过。

*   未明确授权时不创建 PR。


---

## 8. Arsenal 仓库模板

Arsenal 主线模板入口：

*   [Bug report](https://github.com/ChipLTech/arsenal/blob/main/.github/ISSUE_TEMPLATE/bug_report.md)

*   [Feature request](https://github.com/ChipLTech/arsenal/blob/main/.github/ISSUE_TEMPLATE/feature_request.md)

*   [Quarterly Roadmap](https://github.com/ChipLTech/arsenal/blob/main/.github/ISSUE_TEMPLATE/quarterly-roadmap.md)

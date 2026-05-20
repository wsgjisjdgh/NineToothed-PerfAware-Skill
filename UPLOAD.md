# 上传到 GitHub 指南

## 步骤 1: 在 GitHub 上创建仓库

1. 登录 GitHub
2. 点击右上角的 "+" 按钮，选择 "New repository"
3. 填写仓库信息：
   - **Repository name:** `NineToothed-PerfAware-Skill`
   - **Description:** `NineToothed 性能感知算子开发助手 Skill`
   - **Visibility:** 选择 Public 或 Private
   - **Initialize this repository with:** 不要勾选任何选项
4. 点击 "Create repository" 按钮

## 步骤 2: 添加远程仓库

在本地仓库目录中运行以下命令：

```bash
# 添加远程仓库（替换 YOUR_USERNAME 为你的 GitHub 用户名）
git remote add origin https://github.com/YOUR_USERNAME/NineToothed-PerfAware-Skill.git

# 或者使用 SSH（如果你配置了 SSH 密钥）
git remote add origin git@github.com:YOUR_USERNAME/NineToothed-PerfAware-Skill.git
```

## 步骤 3: 推送到 GitHub

```bash
# 推送到 GitHub
git push -u origin master

# 或者如果你使用 main 分支
git push -u origin main
```

## 步骤 4: 验证上传

1. 访问你的 GitHub 仓库页面
2. 确认所有文件都已上传
3. 检查 README.md 是否正确显示

## 步骤 5: 设置仓库描述和主题

在 GitHub 仓库页面：

1. 点击 "About" 部分的齿轮图标
2. 添加描述：`NineToothed 性能感知算子开发助手 Skill`
3. 添加主题标签：`skill`, `operator`, `gpu`, `cuda`, `performance`, `optimization`
4. 点击 "Save changes"

## 步骤 6: 创建 Release（可选）

1. 在仓库页面，点击 "Releases"
2. 点击 "Create a new release"
3. 填写信息：
   - **Tag version:** `v1.0.0`
   - **Release title:** `v1.0.0 - 初始版本`
   - **Description:** 添加版本说明
4. 点击 "Publish release"

## 常见问题

### Q: 如何更改远程仓库 URL？
```bash
# 查看当前远程仓库
git remote -v

# 更改 URL
git remote set-url origin https://github.com/YOUR_USERNAME/NineToothed-PerfAware-Skill.git
```

### Q: 如何删除远程仓库？
1. 在 GitHub 仓库页面，点击 "Settings"
2. 滚动到 "Danger Zone"
3. 点击 "Delete this repository"
4. 输入仓库名称确认删除

### Q: 如何克隆仓库？
```bash
# 克隆仓库
git clone https://github.com/YOUR_USERNAME/NineToothed-PerfAware-Skill.git

# 进入目录
cd NineToothed-PerfAware-Skill
```

## 相关链接

- [GitHub 官方文档](https://docs.github.com/en)
- [Git 官方文档](https://git-scm.com/doc)
- [GitHub CLI 文档](https://cli.github.com/manual/)
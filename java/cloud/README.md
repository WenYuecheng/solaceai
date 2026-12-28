# SolaceAI 多高校微服务后端

请先阅读[模块说明、模型复用与验证范围](../README.md)。以下基础环境命令均从仓库的 `java/` 目录执行。

## P1 基础环境

需要 JDK 21、Maven 3.9、Git；容器运行需要 Docker Compose。原应用保留在根目录，使用独立的 Boot 3.3.5 / Spring AI 1.0.0 依赖。云工程使用 Boot 4，聚合入口为 `cloud/pom.xml`。

## 构建

进入 `java/` 后执行

```sh
mvn -B -f pom.xml package
mvn -B -f cloud/pom.xml verify
mvn -B -f cloud/pom.xml -pl solace-gateway -am package
```

## 本地容器

以下编排仅用于 P1 单体兼容回归，网关显式设置 `SOLACE_GATEWAY_MODE=legacy`。该模式拒绝新学校会话。P2 默认使用多校模式，拒绝旧业务入口，需独立启动身份、租户和知识服务，不能复用此编排作为多校环境。

```sh
bash cloud/scripts/init-config-repo.sh
docker compose -f cloud/compose.yml config --quiet
docker compose -f cloud/compose.yml up --build
```

先启动 Consul，再启动旧应用及配置服务，最后启动网关。网关 http://127.0.0.1:18080 ，旧应用 http://127.0.0.1:18081 ，配置服务 http://127.0.0.1:18888 ，Consul http://127.0.0.1:18500 。Consul 的静态注册文件对旧应用执行 HTTP 健康检查；网关自行注册。旧应用使用容器内临时 H2，关闭 MCP 和真实邮件，容器移除后数据消失。此环境仅供本机开发，禁止使用真实咨询数据。关闭：

```sh
docker compose -f cloud/compose.yml down
```

可选 Nacos：

```sh
bash cloud/scripts/init-governance-env.sh
docker compose -f cloud/compose.yml --profile governance up --build
```

Nacos 使用独立本机端口 18848、19848、18088。规则由独立的 Nacos 配置管理流程写入；默认 data ID 为 `sentinel-rules.properties`，group 为 `SOLACE_GOVERNANCE`。脚本用 openssl 生成临时随机值写入被 Git 忽略的 cloud/.env，权限为 600。Nacos 仅本机隔离试验关闭鉴权。Seata 协调器和 SkyWalking agent 由外部按治理文档单独配置，默认不启动。容器编排仅经过 Compose 配置静态检查，镜像构建与运行需在本机 Docker 环境实测。

## 配置回滚

`cloud/config-repo` 是非敏感配置样例，初始化脚本将其复制到被 Git 管理的独立 `cloud/.local/config-repo`。修改后在该目录提交；Config Server 通过 Git 读取当前 `main`。使用 `git revert` 产生回滚提交，读取 `/solace-gateway/default/main` 核对版本。每次 Config Server 容器启动都会把只读种子复制到可写临时目录，供 JGit 使用。提交更新后，先重启 config 加载种子，再重启 gateway 加载配置。

不使用容器也可构建并实测隔离回滚：

```sh
mvn -B -f cloud/solace-config/pom.xml package
bash cloud/solace-config/scripts/verify-rollback.sh
```

脚本需要本机 18888 空闲，仅操作新建临时 Git 仓库。独立启动时设置 `CONFIG_GIT_URI`，可用 `file:///绝对路径`；`CONFIG_GIT_BASEDIR` 指定克隆目录。默认监听回环地址。Config Server 的读取接口无应用层鉴权；容器网络内地址必须由部署侧限制访问，生产使用需接入网络访问控制、TLS 和身份认证。Git 仓库禁止存放凭据；通过部署环境或密钥管理注入。

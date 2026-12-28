# 本地网关验收

此脚本仅用于 P1 单体回归。启动网关时必须显式设置 `SOLACE_GATEWAY_MODE=legacy`。默认多校模式拒绝旧 API、MCP、SSE 和旧静态管理页。P2 服务需独立启动。

`local_acceptance.py` 会临时注册两条合成服务记录，并测试实例摘除和 SSE 断线。脚本只使用数字回环地址，禁止代理和重定向。

## 前置条件

1. 使用专用、隔离的 Consul dev agent，节点名必须为 `solace-p1-acceptance`。先停止其他连接该 agent 的进程。确认 agent 和 catalog 中均无其他业务注册，仅允许 Consul 自身的 `consul` 服务。不要连接已有共享或生产 Consul。
2. 使用专用端口。Consul HTTP 为 `127.0.0.1:28500`，网关为 `127.0.0.1:28080`，隔离旧应用为 `127.0.0.1:28081`，脚本占用 `127.0.0.1:28082`。Config Server 必须为隔离的回环服务，例如 `127.0.0.1:28888`。Consul 的其他监听端口也应与现有服务隔离，且仅绑定回环。
3. 启动网关时设置 `SERVER_ADDRESS=127.0.0.1`、`SERVER_PORT=28080`、`CONSUL_HOST=127.0.0.1`、`CONSUL_PORT=28500`、`SOLACE_CONFIG_URL=http://127.0.0.1:28888` 和 **`SPRING_CLOUD_CONSUL_DISCOVERY_REGISTER=false`**。确认配置中心也不自动注册。网关必须从该专用 Consul 发现实例。
4. 旧应用须使用独立的合成测试数据库及本地依赖，关闭真实邮件、模型和外部集成。旧应用仅监听回环 28081，健康接口返回 UP，合成无效会话访问 `/api/profile` 返回 401。不要使用真实用户数据。
5. Python 3 标准库即可。脚本会检查节点名、agent 与 catalog 服务列表、旧应用健康和无效会话、网关诊断接口，并在注册前绑定 28082。任何检查失败都会停止。

在仓库根目录执行

```sh
SOLACE_P1_ISOLATED=YES python3 cloud/solace-gateway/scripts/local_acceptance.py
```

脚本验证双实例响应、摘除后路由、Feign 健康调用和伪造身份拒绝。随后接收 121 个 SSE 事件并断开，核对上游感知取消和 POST 调用次数。输出计时与本次专属 UUID 注册 ID。

脚本仅注销本次创建且地址、端口及服务名仍匹配的记录。正常结束、异常和 SIGTERM 都尝试清理。若进程被强制终止或 Consul 不可用，按输出的专属 ID 核对后清理，不要批量注销服务。

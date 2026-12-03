import { resolve } from 'node:path'
import { loadAgentHubFromFile } from '../config.js'
import { SqliteAgentGatewayStorage } from '../storage/sqlite.js'
import { createAgentGatewayServer } from './http.js'

const port = Number(process.env['PORT'] ?? 4091)
const configPath = resolve(process.env['AGENTS_CONFIG'] ?? 'agents.json')
const dbPath = resolve(process.env['AGENTS_DB'] ?? '.oh-agents/agents.db')
const mcpGatewayUrl = (process.env['MCP_GATEWAY_URL'] ?? 'http://127.0.0.1:4090').replace(/\/+$/, '')

const storage = new SqliteAgentGatewayStorage(dbPath)
const hub = loadAgentHubFromFile(configPath, storage, { mcpGatewayUrl })

const server = createAgentGatewayServer(hub)
server.listen(port, '127.0.0.1', () => {
  console.log(`oh-agents gateway listening on http://127.0.0.1:${port}`)
  console.log(`- Control Plane: http://127.0.0.1:${port}/api/control-plane`)
  console.log(`- Subagent Tools: http://127.0.0.1:${port}/api/tools`)
  console.log(`- SQLite DB:      ${dbPath}`)
})

for (const sig of ['SIGINT', 'SIGTERM'] as const) {
  process.once(sig, () => {
    server.close()
    storage.close()
    process.exit(0)
  })
}

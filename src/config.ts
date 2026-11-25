import { existsSync, readFileSync } from 'node:fs'
import { AgentHub } from './gateway/hub.js'
import type { SubagentRunnerOptions } from './runner/subagent.js'
import type { AgentGatewayStorage } from './storage/sqlite.js'
import type { SubagentConfigEntry } from './types.js'

export interface AgentConfigFile {
  readonly agents: Readonly<Record<string, SubagentConfigEntry>>
}

export function createAgentHubFromConfig(
  config: AgentConfigFile,
  storage?: AgentGatewayStorage,
  runnerOptions: SubagentRunnerOptions = {},
): AgentHub {
  const hub = new AgentHub(storage, runnerOptions)
  if (storage) {
    const persisted = storage.loadAgents()
    for (const rec of persisted) {
      hub.register(rec.name, rec.entry, rec.enabled, false)
    }
    const existingNames = new Set(persisted.map(r => r.name))
    for (const [name, entry] of Object.entries(config.agents ?? {})) {
      if (!existingNames.has(name)) {
        hub.register(name, entry, true, true)
      }
    }
    return hub
  }
  for (const [name, entry] of Object.entries(config.agents ?? {})) {
    hub.register(name, entry, true, false)
  }
  return hub
}

export function loadAgentHubFromFile(
  filePath: string,
  storage?: AgentGatewayStorage,
  runnerOptions: SubagentRunnerOptions = {},
): AgentHub {
  if (!existsSync(filePath)) return createAgentHubFromConfig({ agents: {} }, storage, runnerOptions)
  const raw = readFileSync(filePath, 'utf8')
  const parsed = JSON.parse(raw) as AgentConfigFile
  return createAgentHubFromConfig(parsed, storage, runnerOptions)
}

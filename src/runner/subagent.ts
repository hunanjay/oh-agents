import { join } from 'node:path'
import {
  AnthropicProvider,
  CredentialStore,
  DeepSeekProvider,
  EventBus,
  OpenAICompatibleProvider,
  ReplayProvider,
  RulePolicy,
  ToolRegistry,
  createPiTools,
  run,
  type LLMProvider,
} from 'openharness'
import type {
  ProviderId,
  RouteHandoffPayload,
  SubagentConfigEntry,
  SubagentExecutionResult,
} from '../types.js'

/**
 * Assemble the isolated initial user prompt for a Subagent from the Route Agent's explicit handoff payload.
 * No conversation history from the Route Agent or sibling Subagents is ever included.
 */
export function buildSubagentHandoffPrompt(payload: RouteHandoffPayload): string {
  const sections: string[] = [`## Delegated Task\n${payload.task.trim()}`]
  if (payload.context?.trim()) {
    sections.push(`## Context from Route Agent\n${payload.context.trim()}`)
  }
  if (payload.files && payload.files.length > 0) {
    const cleanFiles = payload.files.map(f => f.trim()).filter(Boolean)
    if (cleanFiles.length > 0) {
      sections.push(`## Target Files to Inspect\n${cleanFiles.map(f => `- ${f}`).join('\n')}`)
    }
  }
  return sections.join('\n\n')
}

export interface SubagentRunnerOptions {
  readonly credentialStore?: CredentialStore
  readonly providerFactory?: (agentName: string, entry: SubagentConfigEntry, payload: RouteHandoffPayload) => LLMProvider
  readonly defaultCwd?: string
}

export function resolveSubagentProvider(
  agentName: string,
  entry: SubagentConfigEntry,
  payload: RouteHandoffPayload,
  credentialStore: CredentialStore,
): LLMProvider {
  const providerId: ProviderId = entry.provider ?? payload.routeProvider?.provider ?? 'replay'
  const model = entry.model?.trim() || payload.routeProvider?.model?.trim() || ''
  const inlineKey = payload.routeProvider?.apiKey?.trim() || ''
  const baseUrl = payload.routeProvider?.baseUrl?.trim() || undefined
  const thinking = entry.thinking ?? payload.routeProvider?.thinking

  switch (providerId) {
    case 'replay':
      return new ReplayProvider([
        {
          stopReason: 'end_turn',
          content: [
            {
              type: 'text',
              text: `[Subagent ${agentName} Report]\nCompleted isolated task: "${payload.task}"${
                payload.context ? `\nVerified route context (${payload.context.length} chars).` : ''
              }${payload.files?.length ? `\nChecked files: ${payload.files.join(', ')}` : ''}`,
            },
          ],
          usage: { inputTokens: 120, outputTokens: 45 },
        },
      ])
    case 'deepseek-native': {
      const apiKey = credentialStore.resolve('deepseek', inlineKey)
      if (!apiKey) throw new Error(`Missing DeepSeek API key for subagent "${agentName}"`)
      return new DeepSeekProvider({
        apiKey,
        model: model || 'deepseek-flash',
        ...(baseUrl ? { baseUrl } : {}),
        ...(thinking !== undefined ? { thinking } : { thinking: true }),
      })
    }
    case 'anthropic': {
      const apiKey = credentialStore.resolve('anthropic', inlineKey)
      if (!apiKey) throw new Error(`Missing Anthropic API key for subagent "${agentName}"`)
      return new AnthropicProvider({
        apiKey,
        model: model || 'claude-3-7-sonnet-latest',
        ...(baseUrl ? { baseUrl } : {}),
      })
    }
    case 'deepseek':
    case 'openai':
    case 'volcengine':
    case 'qwen': {
      const apiKey = credentialStore.resolve(providerId, inlineKey)
      if (!apiKey) throw new Error(`Missing ${providerId} API key for subagent "${agentName}"`)
      const defaults: Record<typeof providerId, string> = {
        deepseek: 'deepseek-flash',
        openai: 'gpt-4o-mini',
        volcengine: 'doubao-1-5-pro-32k-250115',
        qwen: 'qwen-plus',
      }
      return new OpenAICompatibleProvider({
        vendor: providerId,
        apiKey,
        model: model || defaults[providerId],
        ...(providerId === 'deepseek' && thinking !== undefined ? { thinking } : {}),
        ...(baseUrl ? { baseUrl } : {}),
      })
    }
  }
}

/**
 * Execute a single Subagent in a fresh, isolated OpenHarness `run()` loop.
 */
export async function runIsolatedSubagent(
  agentName: string,
  entry: SubagentConfigEntry,
  payload: RouteHandoffPayload,
  options: SubagentRunnerOptions = {},
  signal?: AbortSignal,
): Promise<SubagentExecutionResult> {
  const startedAt = performance.now()
  const cwd = payload.cwd?.trim() || options.defaultCwd || process.cwd()
  const credentialStore =
    options.credentialStore ?? new CredentialStore(join(process.cwd(), '.openharness', 'credentials.json'))

  const provider = options.providerFactory
    ? options.providerFactory(agentName, entry, payload)
    : resolveSubagentProvider(agentName, entry, payload, credentialStore)

  const allowedSet = new Set(entry.allowedTools ?? ['read', 'glob', 'grep'])
  const tools = new ToolRegistry()
  for (const tool of createPiTools(cwd)) {
    if (allowedSet.has(tool.name) || allowedSet.has('*')) {
      tools.register(tool)
    }
  }

  const events = new EventBus()
  let toolCalls = 0
  let inputTokens = 0
  let outputTokens = 0
  events.on(ev => {
    if (ev.type === 'tool/result') toolCalls++
    if (ev.type === 'llm/response' && ev.output.usage) {
      inputTokens += ev.output.usage.inputTokens
      outputTokens += ev.output.usage.outputTokens
    }
  })

  const handoffTask = buildSubagentHandoffPrompt(payload)
  const result = await run({
    task: handoffTask,
    provider,
    tools,
    // Inside the isolated subagent run, allowed tools execute autonomously once the Route Agent approved the delegation.
    policy: new RulePolicy({ defaultVerdict: 'allow' }),
    mode: 'full_access',
    cwd,
    maxTurns: entry.maxTurns ?? 12,
    system: {
      basePrompt: entry.systemPrompt,
      includeRuntimeContext: true,
      runtimeContext: true,
    },
    events,
    ...(signal ? { signal } : {}),
  })

  const durationMs = Math.max(1, Math.round(performance.now() - startedAt))
  const finalTexts = result.response.content
    .filter((b): b is { type: 'text'; text: string } => b.type === 'text')
    .map(b => b.text.trim())
    .filter(Boolean)

  const body =
    finalTexts.length > 0
      ? finalTexts.join('\n\n')
      : `(Subagent "${agentName}" finished with reason: ${result.reason})`

  return {
    content: body,
    ...(result.reason === 'max_tokens' ? { isError: true } : {}),
    turns: result.turns,
    durationMs,
    toolCalls,
    inputTokens,
    outputTokens,
  }
}

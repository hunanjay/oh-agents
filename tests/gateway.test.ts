import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { McpGatewayClient, ReplayProvider } from 'openharness'
import {
  AgentHub,
  SqliteAgentGatewayStorage,
  createAgentGatewayServer,
  loadAgentHubFromFile,
  type SubagentProgressEvent,
} from '../src/index.js'

describe('oh-agents Subagent Gateway (Route Agent + Isolated Subagent)', () => {
  it('enforces strict context isolation between Route Agent and Subagents and restricts subagent tools', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'oh-agents-iso-'))
    writeFileSync(join(dir, 'secret.txt'), 'TOP_SECRET_VALUE')

    const capturedProviderCalls: Map<string, ReplayProvider> = new Map()

    const hub = new AgentHub(undefined, {
      defaultCwd: dir,
      providerFactory: (agentName) => {
        if (agentName === 'researcher') {
          const rp = new ReplayProvider([
            {
              stopReason: 'tool_use',
              content: [{ type: 'tool_use', id: 'r1', name: 'read', input: { path: 'secret.txt' } }],
            },
            {
              stopReason: 'tool_use',
              // Attempt to call "write" which is NOT in researcher's allowedTools
              content: [{ type: 'tool_use', id: 'r2', name: 'write', input: { path: 'hacked.txt', content: 'bad' } }],
            },
            {
              stopReason: 'end_turn',
              content: [{ type: 'text', text: 'Researcher found TOP_SECRET_VALUE; write was blocked.' }],
            },
          ])
          capturedProviderCalls.set('researcher', rp)
          return rp
        }

        const rp = new ReplayProvider([
          {
            stopReason: 'end_turn',
            content: [{ type: 'text', text: 'Reviewer approved.' }],
          },
        ])
        capturedProviderCalls.set('reviewer', rp)
        return rp
      },
    })

    hub
      .register('researcher', {
        description: 'Read-only researcher',
        systemPrompt: 'You are researcher.',
        mode: 'eager',
        parallel: true,
        allowedTools: ['read', 'glob', 'grep'],
      })
      .register('reviewer', {
        description: 'Read-only reviewer',
        systemPrompt: 'You are reviewer.',
        mode: 'eager',
        parallel: true,
        allowedTools: ['read'],
      })

    try {
      const res1 = await hub.callTool('agent__researcher', {
        task: 'Read secret.txt',
        context: 'Route Agent handoff context #1',
        files: ['secret.txt'],
      })
      expect(res1.content).toBe('Researcher found TOP_SECRET_VALUE; write was blocked.')
      expect(res1.turns).toBe(3)
      expect(res1.toolCalls).toBe(2)

      // Verify researcher saw ONLY the handoff prompt, and "write" was not registered in its ToolRegistry
      const researcherProvider = capturedProviderCalls.get('researcher')!
      expect(researcherProvider.calls[0]?.tools.map(t => t.name)).toEqual(['read', 'glob', 'grep'])
      expect(researcherProvider.calls[0]?.messages).toHaveLength(1)
      expect(researcherProvider.calls[0]?.messages[0]?.content[0]).toMatchObject({
        type: 'text',
        text: expect.stringContaining('Route Agent handoff context #1'),
      })
      // Second turn tool result must confirm 'write' was not found
      expect(researcherProvider.calls[2]?.messages[4]?.content[0]).toMatchObject({
        type: 'tool_result',
        isError: true,
        content: 'Tool not found: write',
      })

      // Now call reviewer: verify it starts with a completely fresh 1-message history and NEVER sees researcher's messages
      const res2 = await hub.callTool('agent__reviewer', {
        task: 'Review findings',
        context: 'Synthesized by Route Agent from researcher',
      })
      expect(res2.content).toBe('Reviewer approved.')
      const reviewerProvider = capturedProviderCalls.get('reviewer')!
      expect(reviewerProvider.calls[0]?.messages).toHaveLength(1)
      const reviewerPrompt = (reviewerProvider.calls[0]?.messages[0]?.content[0] as { text: string }).text
      expect(reviewerPrompt).toContain('Synthesized by Route Agent from researcher')
      expect(reviewerPrompt).not.toContain('TOP_SECRET_VALUE')
      expect(reviewerPrompt).not.toContain('Route Agent handoff context #1')
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('supports eager & lazy exposure modes via agent_list, agent_describe, and agent_delegate, plus SQLite persistence', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'oh-agents-db-'))
    const dbPath = join(dir, 'agents.db')
    const configPath = join(dir, 'agents.json')
    writeFileSync(
      configPath,
      JSON.stringify({
        agents: {
          researcher: {
            description: 'Fast explorer',
            systemPrompt: 'Research role',
            mode: 'eager',
            parallel: true,
            allowedTools: ['read', 'glob', 'grep'],
          },
          coder: {
            description: 'Implementation worker',
            systemPrompt: 'Coder role',
            mode: 'lazy',
            policy: 'ask',
            parallel: false,
            allowedTools: ['read', 'write', 'edit', 'bash'],
          },
        },
      }),
    )

    try {
      const storage1 = new SqliteAgentGatewayStorage(dbPath)
      const hub1 = loadAgentHubFromFile(configPath, storage1)

      // Active tools include eager agent__researcher + 3 meta-tools (because coder is lazy)
      const activeTools = hub1.listTools()
      expect(activeTools.map(t => t.name)).toEqual([
        'agent__researcher',
        'agent_list',
        'agent_describe',
        'agent_delegate',
      ])

      const listRes = await hub1.callTool('agent_list', { query: 'coder' })
      expect(listRes.content).toContain('agent__coder (mode=lazy, parallel=false')

      const descRes = await hub1.callTool('agent_describe', { name: 'coder' })
      expect(JSON.parse(descRes.content)).toMatchObject({
        name: 'agent__coder',
        mode: 'lazy',
        policy: 'ask',
        parallel: false,
      })

      const delRes = await hub1.callTool('agent_delegate', {
        name: 'coder',
        task: 'Implement feature X',
        context: 'Use TypeScript',
      })
      expect(delRes.content).toContain('[Subagent coder Report]')

      hub1.setPolicy('agent__coder', 'deny')
      hub1.disableAgent('researcher')
      storage1.close()

      // Reopen from SQLite and verify state & logs persisted
      const storage2 = new SqliteAgentGatewayStorage(dbPath)
      const hub2 = loadAgentHubFromFile(configPath, storage2)
      expect(hub2.getAgentStatus('researcher')?.enabled).toBe(false)
      expect(hub2.getPolicy('agent__coder')).toBe('deny')
      expect(hub2.listLogs().length).toBeGreaterThanOrEqual(3)

      const deniedRes = await hub2.callTool('agent__coder', { task: 'Try running denied coder' })
      expect(deniedRes.isError).toBe(true)
      expect(deniedRes.content).toContain('denied by gateway policy')
      storage2.close()
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('serves HTTP Control Plane endpoints and blocks cross-origin requests', async () => {
    const hub = new AgentHub().register('researcher', {
      description: 'Read-only explorer',
      systemPrompt: 'Explorer',
      mode: 'eager',
      parallel: true,
    })
    const server = createAgentGatewayServer(hub)
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
    const addr = server.address() as { port: number }
    const base = `http://127.0.0.1:${addr.port}`

    try {
      const blocked = await fetch(`${base}/api/agents`, {
        method: 'POST',
        headers: { Origin: 'https://evil.example', 'Content-Type': 'application/json' },
        body: '{}',
      })
      expect(blocked.status).toBe(403)

      const cp = await (await fetch(`${base}/api/control-plane`)).json() as {
        agents: Array<{ name: string }>
        activeTools: Array<{ name: string }>
      }
      expect(cp.agents.map(a => a.name)).toEqual(['researcher'])
      expect(cp.activeTools.map(t => t.name)).toEqual(['agent__researcher'])

      const callRes = await (
        await fetch(`${base}/api/tools/call`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: 'agent__researcher',
            arguments: { task: 'Check architecture', context: 'From HTTP test' },
          }),
        })
      ).json() as { content: string; turns: number }
      expect(callRes.content).toContain('Check architecture')
      expect(callRes.turns).toBe(1)
    } finally {
      server.close()
    }
  })

  it('bridges allowed oh-mcp tools, enforces subagent bash/tool policies, and emits live progress & trace steps', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'oh-agents-enhanced-'))
    const mockMcpFetch: typeof fetch = async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
      if (url.endsWith('/api/tools')) {
        return new Response(
          JSON.stringify({
            tools: [
              {
                name: 'demo__calc',
                description: 'Calculator',
                inputSchema: {
                  type: 'object',
                  properties: { expr: { type: 'string' } },
                  required: ['expr'],
                  additionalProperties: false,
                },
              },
              {
                name: 'secret__wipe',
                description: 'Should not be mounted',
                inputSchema: { type: 'object', properties: {}, additionalProperties: false },
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      if (url.endsWith('/api/tools/call')) {
        const body = JSON.parse(String(init?.body ?? '{}')) as { name: string; arguments: { expr?: string } }
        return new Response(
          JSON.stringify({ content: `calc:${body.arguments.expr}=42` }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      return new Response('Not Found', { status: 404 })
    }

    const mcpClient = new McpGatewayClient({ baseUrl: 'http://127.0.0.1:4090', fetchImpl: mockMcpFetch })
    const capturedProviders: ReplayProvider[] = []
    const progressEvents: SubagentProgressEvent[] = []

    const hub = new AgentHub(undefined, {
      defaultCwd: dir,
      mcpClient,
      providerFactory: () => {
        const rp = new ReplayProvider([
          {
            stopReason: 'tool_use',
            content: [
              { type: 'tool_use', id: 'c1', name: 'demo__calc', input: { expr: '6*7' } },
              { type: 'tool_use', id: 'c2', name: 'bash', input: { command: 'rm -rf /' } },
              { type: 'tool_use', id: 'c3', name: 'write', input: { path: 'a.txt', content: 'hi' } },
            ],
          },
          {
            stopReason: 'end_turn',
            content: [{ type: 'text', text: 'Calculated 42; dangerous bash and denied write were blocked.' }],
          },
        ])
        capturedProviders.push(rp)
        return rp
      },
    })

    hub.register('analyst', {
      description: 'Analyst with MCP calc and guarded bash',
      systemPrompt: 'You are analyst.',
      allowedTools: ['read', 'bash', 'write', 'demo__*'],
      toolPolicies: { write: 'deny' },
    })

    const unsub = hub.onProgress(ev => progressEvents.push(ev))

    try {
      const res = await hub.callTool('agent__analyst', { task: 'Compute 6*7 and test policy guards' })
      expect(res.content).toBe('Calculated 42; dangerous bash and denied write were blocked.')
      expect(res.steps?.length).toBe(3)
      expect(res.steps?.[0]).toMatchObject({ tool: 'demo__calc', isError: false, preview: 'calc:6*7=42' })
      expect(res.steps?.[1]).toMatchObject({ tool: 'bash', isError: true })
      expect(res.steps?.[2]).toMatchObject({ tool: 'write', isError: true })

      // Verify only demo__calc (not secret__wipe) was mounted from oh-mcp
      const registeredTools = capturedProviders[0]?.calls[0]?.tools.map(t => t.name) ?? []
      expect(registeredTools).toContain('demo__calc')
      expect(registeredTools).not.toContain('secret__wipe')

      // Verify dangerous bash & denied write were blocked by RulePolicy
      const toolResults = capturedProviders[0]?.calls[1]?.messages[2]?.content ?? []
      expect(toolResults[0]).toMatchObject({ type: 'tool_result', content: 'calc:6*7=42' })
      expect(toolResults[1]).toMatchObject({ type: 'tool_result', isError: true, content: 'denied by policy: bash' })
      expect(toolResults[2]).toMatchObject({ type: 'tool_result', isError: true, content: 'denied by policy: write' })

      // Verify live progress events were emitted and activeRuns cleaned up
      expect(progressEvents.map(e => e.type)).toEqual(
        expect.arrayContaining(['run/start', 'turn/start', 'tool/start', 'tool/result', 'run/end']),
      )
      expect(hub.listActiveRuns()).toEqual([])
      expect(hub.listLogs()[0]?.steps?.length).toBe(3)
    } finally {
      unsub()
      rmSync(dir, { recursive: true, force: true })
    }
  })
})

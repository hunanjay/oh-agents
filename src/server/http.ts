import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http'
import type { AgentHub } from '../gateway/hub.js'
import type { ExposureMode, PolicyAction, RouteHandoffPayload, SubagentConfigEntry } from '../types.js'

const MAX_JSON_BODY_BYTES = 10 * 1024 * 1024

class HttpRequestError extends Error {
  constructor(readonly statusCode: number, message: string) {
    super(message)
  }
}

async function readJsonBody<T>(req: IncomingMessage, maxBytes = MAX_JSON_BODY_BYTES): Promise<T> {
  const chunks: Buffer[] = []
  let total = 0
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
    total += buf.length
    if (total > maxBytes) {
      throw new HttpRequestError(413, `Payload exceeds maximum size of ${maxBytes} bytes`)
    }
    chunks.push(buf)
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8')) as T
  } catch {
    throw new HttpRequestError(400, 'Malformed JSON request body')
  }
}

function isAllowedOrigin(origin: string | undefined, host: string | undefined): boolean {
  if (!origin) return true
  try {
    const parsed = new URL(origin)
    if (!['localhost', '127.0.0.1', '[::1]'].includes(parsed.hostname)) return false
    if (host && origin === `http://${host}`) return true
    return ['3090', '4090', '4091', '5173'].includes(parsed.port)
  } catch {
    return false
  }
}

function sendJson(res: ServerResponse, status: number, payload: unknown, origin?: string): void {
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    ...(origin ? { 'Access-Control-Allow-Origin': origin, Vary: 'Origin' } : {}),
    'Access-Control-Allow-Methods': 'GET, POST, PATCH, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization, X-Agent-Client',
  })
  res.end(JSON.stringify(payload))
}

export function createAgentGatewayServer(hub: AgentHub): Server {
  return createServer(async (req, res) => {
    const host = req.headers.host
    if (host) {
      let allowedHost = false
      try {
        const parsed = new URL(`http://${host}`)
        allowedHost = ['localhost', '127.0.0.1', '[::1]'].includes(parsed.hostname)
      } catch {
        allowedHost = false
      }
      if (!allowedHost) {
        res.writeHead(403)
        res.end('Forbidden')
        return
      }
    }

    const origin = req.headers.origin
    if (!isAllowedOrigin(origin, host) || req.headers['sec-fetch-site'] === 'cross-site') {
      res.writeHead(403)
      res.end('Forbidden')
      return
    }

    if (req.method === 'OPTIONS') {
      res.writeHead(204, {
        ...(origin ? { 'Access-Control-Allow-Origin': origin, Vary: 'Origin' } : {}),
        'Access-Control-Allow-Methods': 'GET, POST, PATCH, DELETE, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type, Authorization, X-Agent-Client',
      })
      res.end()
      return
    }

    const url = new URL(req.url ?? '/', 'http://127.0.0.1')

    try {
      if (req.method === 'GET' && url.pathname === '/health') {
        sendJson(res, 200, { ok: true, agents: hub.listAgents() }, origin)
        return
      }

      if (req.method === 'GET' && url.pathname === '/api/control-plane') {
        sendJson(
          res,
          200,
          {
            startedAt: hub.startedAt,
            agents: hub.listAgents(),
            activeTools: hub.listTools(),
            catalogTools: hub.listCatalogTools(true),
            activeRuns: hub.listActiveRuns(),
            logs: hub.listLogs(100),
            policies: hub.getAllPolicies(),
          },
          origin,
        )
        return
      }

      if (req.method === 'GET' && url.pathname === '/api/runs/active') {
        sendJson(res, 200, { activeRuns: hub.listActiveRuns() }, origin)
        return
      }

      if (req.method === 'GET' && url.pathname === '/api/events') {
        res.writeHead(200, {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-cache, no-transform',
          Connection: 'keep-alive',
          ...(origin ? { 'Access-Control-Allow-Origin': origin, Vary: 'Origin' } : {}),
        })
        res.write(`event: snapshot\ndata: ${JSON.stringify({ activeRuns: hub.listActiveRuns() })}\n\n`)
        const unsubscribe = hub.onProgress(event => {
          res.write(`event: subagent_progress\ndata: ${JSON.stringify(event)}\n\n`)
        })
        const heartbeat = setInterval(() => {
          res.write(': heartbeat\n\n')
        }, 15_000)
        req.on('close', () => {
          clearInterval(heartbeat)
          unsubscribe()
        })
        return
      }

      if (req.method === 'GET' && url.pathname === '/api/agents') {
        sendJson(res, 200, { agents: hub.listAgents() }, origin)
        return
      }

      if (req.method === 'POST' && url.pathname === '/api/agents') {
        const body = await readJsonBody<{ name: string; enabled?: boolean } & SubagentConfigEntry>(req)
        if (!body?.name || !body?.description || !body?.systemPrompt) {
          sendJson(res, 400, { error: 'Subagent requires "name", "description", and "systemPrompt"' }, origin)
          return
        }
        hub.register(body.name, body, body.enabled ?? true, true)
        sendJson(res, 200, { agents: hub.listAgents() }, origin)
        return
      }

      if (url.pathname.startsWith('/api/agents/')) {
        const rest = url.pathname.slice('/api/agents/'.length).split('/')
        const agentName = decodeURIComponent(rest[0] ?? '')
        const action = rest[1]

        if (req.method === 'POST' && action === 'enable') {
          hub.enableAgent(agentName)
          sendJson(res, 200, { agents: hub.listAgents() }, origin)
          return
        }
        if (req.method === 'POST' && action === 'disable') {
          hub.disableAgent(agentName)
          sendJson(res, 200, { agents: hub.listAgents() }, origin)
          return
        }
        if (req.method === 'PATCH' && !action) {
          const patch = await readJsonBody<
            Partial<SubagentConfigEntry> & {
              mode?: ExposureMode
              policy?: PolicyAction
              enabled?: boolean
            }
          >(req)
          hub.updateAgent(agentName, patch)
          sendJson(res, 200, { agents: hub.listAgents() }, origin)
          return
        }
        if (req.method === 'DELETE' && !action) {
          const deleted = hub.removeAgent(agentName)
          sendJson(res, 200, { deleted, agents: hub.listAgents() }, origin)
          return
        }
      }

      if (req.method === 'GET' && url.pathname === '/api/tools') {
        const includeCatalog = url.searchParams.get('all') === 'true'
        const includeDisabled = url.searchParams.get('disabled') === 'true'
        const tools = includeCatalog ? hub.listCatalogTools(includeDisabled) : hub.listTools()
        sendJson(res, 200, { tools }, origin)
        return
      }

      if (req.method === 'POST' && url.pathname === '/api/tools/call') {
        const body = await readJsonBody<{
          name?: string
          arguments?: Record<string, unknown>
          cwd?: string
          client?: string
          routeProvider?: RouteHandoffPayload['routeProvider']
        }>(req)
        if (!body?.name || typeof body.name !== 'string') {
          sendJson(res, 400, { error: 'Missing tool "name"' }, origin)
          return
        }
        const args =
          body.arguments && typeof body.arguments === 'object' && !Array.isArray(body.arguments)
            ? body.arguments
            : {}
        const result = await hub.callTool(body.name, args, {
          ...(body.cwd ? { cwd: body.cwd } : {}),
          ...(body.client ? { client: body.client } : {}),
          ...(body.routeProvider ? { routeProvider: body.routeProvider } : {}),
        })
        sendJson(res, 200, result, origin)
        return
      }

      if (req.method === 'POST' && url.pathname === '/api/policies') {
        const body = await readJsonBody<{ tool: string; policy: PolicyAction }>(req)
        if (body?.tool && body?.policy) {
          hub.setPolicy(body.tool, body.policy)
        }
        sendJson(res, 200, { policies: hub.getAllPolicies(), agents: hub.listAgents() }, origin)
        return
      }

      if (req.method === 'GET' && url.pathname === '/api/logs') {
        sendJson(res, 200, { logs: hub.listLogs(100) }, origin)
        return
      }

      sendJson(res, 404, { error: 'Not Found' }, origin)
    } catch (error) {
      const status = error instanceof HttpRequestError ? error.statusCode : 500
      const message = error instanceof Error ? error.message : String(error)
      sendJson(res, status, { error: message }, origin)
    }
  })
}

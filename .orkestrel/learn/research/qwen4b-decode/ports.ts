// Reads whether a loopback port is free, for the store and miss probes beside it.
import { createServer } from 'node:net'

/** Resolves true when a listener can take the port on 127.0.0.1, and false when one holds it. */
export function checkPort(port: number): Promise<boolean> {
	return new Promise((done, fail) => {
		const server = createServer()
		server.once('error', (error) => {
			if ('code' in error && error.code === 'EADDRINUSE') done(false)
			else fail(error)
		})
		server.listen(port, '127.0.0.1', () => server.close(() => done(true)))
	})
}

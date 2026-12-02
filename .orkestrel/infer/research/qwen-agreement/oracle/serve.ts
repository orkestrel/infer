// Runs `ollama serve` for a dedicated daemon and appends its standard error to a log file, passing each
// byte on, because `StudyGenerationDaemon` keeps no log. Arguments: the Ollama binary, the log file.
import { spawn } from 'node:child_process'
import { createWriteStream } from 'node:fs'

const [executable = '', path = ''] = process.argv.slice(2)
const log = createWriteStream(path, { flags: 'a' })
const child = spawn(executable, ['serve'], {
	stdio: ['ignore', 'ignore', 'pipe'],
	windowsHide: true,
})
child.stderr.on('data', (chunk: Buffer) => {
	log.write(chunk)
	process.stderr.write(chunk)
})
child.once('exit', (code) => {
	process.exitCode = code ?? 1
})

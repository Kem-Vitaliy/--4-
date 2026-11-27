const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const nodes = new Map();
const edits = new Map();
let accepted = false;
let submissions = 0;

class Element {
  constructor() {
    this.listeners = {};
    this.children = [];
    this.classList = { add() {} };
  }
  set id(id) { nodes.set(id, this); }
  addEventListener(name, fn) { this.listeners[name] = fn; }
  append(...items) { this.children.push(...items); }
  querySelector() { return new Element(); }
}

class Stream {
  constructor() { this.handlers = {}; }
  close() {}
  addEventListener(name, fn) { this.handlers[name] = fn; }
  event(name, data) { this.handlers[name]({data: JSON.stringify(data)}); }
}

const context = vm.createContext({
  document: {
    createElement: () => new Element(),
    getElementById: id => {
      if (!nodes.has(id)) nodes.set(id, new Element());
      return nodes.get(id);
    },
  },
  window: {addEventListener() {}},
  crypto: {randomUUID: () => 'test-client'},
  setInterval: () => 1, clearInterval() {}, setTimeout() {},
  performance: {now: () => 5},
  EventSource: Stream,
  localStorage: {getItem: key => edits.get(key) ?? null, setItem: (key, value) => edits.set(key, value)},
  confirm: () => accepted,
  fetch: async (url, options) => {
    if (options?.method === 'POST') submissions++;
    return {ok: true, json: async () => options?.method === 'POST' ? {draft_id: 'new'} : []};
  },
});
const html = fs.readFileSync('app/templates/index.html', 'utf8');
vm.runInContext(html.split('<script>')[1].split('</script>')[0], context);
const run = code => vm.runInContext(code, context);

async function main() {
  run("open('original', 'd01')");
  assert(nodes.get('draft-text').readOnly);
  const source = run('current.source');
  source.event('delta', {text: 'first'});
  source.event('status', {status: 'running', reset: true});
  source.event('delta', {text: 'final'});
  assert.equal(nodes.get('draft-text').value, 'final');
  source.event('done', {text: 'final'});
  const input = nodes.get('draft-text');
  assert.equal(input.readOnly, false);
  input.value = 'operator edit';
  input.listeners.input();
  await run("regenerate('d01')");
  assert.equal(submissions, 0);
  assert.equal(input.value, 'operator edit');
  accepted = true;
  await run("regenerate('d01')");
  assert.equal(submissions, 1);
  run("open('original', 'd01')");
  run('current.source').event('done', {text: 'final'});
  assert.equal(nodes.get('draft-text').value, 'operator edit');
  console.log('Editor preserves edits on declined retry, accepted retry and reopening; stream reset passed.');
}
main().catch(error => { console.error(error); process.exitCode = 1; });

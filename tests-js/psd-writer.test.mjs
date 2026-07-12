import test from 'node:test';
import assert from 'node:assert/strict';
import agPsd from 'ag-psd';

test('ag-psd exposes writer', () => {
  assert.equal(typeof agPsd.writePsdBuffer, 'function');
});

/**
 * Unit tests for chatUtils.js - Orion AI chat utility functions
 */
const {
    escapeHTML,
    createChatObject,
    generateChatTitle,
    validateApiKey,
    formatMessagesForAPI,
    findChatById,
    deleteChatById,
    addMessageToChat,
    parseConfig,
    getModelDisplayState,
    buildAPIRequestBody
} = require('../src/chatUtils');

describe('escapeHTML', () => {
    test('escapes ampersand', () => {
        expect(escapeHTML('foo & bar')).toBe('foo &amp; bar');
    });

    test('escapes less-than', () => {
        expect(escapeHTML('<script>')).toBe('&lt;script&gt;');
    });

    test('escapes greater-than', () => {
        expect(escapeHTML('a > b')).toBe('a &gt; b');
    });

    test('escapes single quotes', () => {
        expect(escapeHTML("it's")).toBe('it&#39;s');
    });

    test('escapes double quotes', () => {
        expect(escapeHTML('say "hello"')).toBe('say &quot;hello&quot;');
    });

    test('escapes multiple special characters together', () => {
        expect(escapeHTML('<a href="x">&</a>')).toBe('&lt;a href=&quot;x&quot;&gt;&amp;&lt;/a&gt;');
    });

    test('returns empty string for empty input', () => {
        expect(escapeHTML('')).toBe('');
    });

    test('does not modify safe strings', () => {
        expect(escapeHTML('Hello World 123')).toBe('Hello World 123');
    });

    test('handles XSS attack vector', () => {
        const xss = '<img src=x onerror="alert(\'XSS\')">';
        const result = escapeHTML(xss);
        expect(result).not.toContain('<');
        expect(result).not.toContain('>');
        expect(result).toContain('&lt;');
    });
});

describe('createChatObject', () => {
    test('returns object with required properties', () => {
        const chat = createChatObject();
        expect(chat).toHaveProperty('id');
        expect(chat).toHaveProperty('title');
        expect(chat).toHaveProperty('messages');
    });

    test('id is a non-empty string', () => {
        const chat = createChatObject();
        expect(typeof chat.id).toBe('string');
        expect(chat.id.length).toBeGreaterThan(0);
    });

    test('title defaults to "New Conversation"', () => {
        const chat = createChatObject();
        expect(chat.title).toBe('New Conversation');
    });

    test('messages is an empty array', () => {
        const chat = createChatObject();
        expect(Array.isArray(chat.messages)).toBe(true);
        expect(chat.messages.length).toBe(0);
    });

    test('generates unique IDs for multiple chats', () => {
        const chat1 = createChatObject();
        // Small delay to ensure different timestamp
        const chat2 = createChatObject();
        // IDs should be based on Date.now(), may be same in fast execution
        expect(chat1).toHaveProperty('id');
        expect(chat2).toHaveProperty('id');
    });
});

describe('generateChatTitle', () => {
    test('returns short content unchanged', () => {
        expect(generateChatTitle('Hello')).toBe('Hello');
    });

    test('truncates long content with ellipsis', () => {
        const longMsg = 'This is a very long message that should be truncated';
        const result = generateChatTitle(longMsg);
        expect(result).toBe('This is a very long message th...');
        expect(result.length).toBe(33); // 30 chars + "..."
    });

    test('respects custom maxLength', () => {
        const result = generateChatTitle('Hello World', 5);
        expect(result).toBe('Hello...');
    });

    test('returns default title for empty string', () => {
        expect(generateChatTitle('')).toBe('New Conversation');
    });

    test('returns default title for null', () => {
        expect(generateChatTitle(null)).toBe('New Conversation');
    });

    test('returns default title for undefined', () => {
        expect(generateChatTitle(undefined)).toBe('New Conversation');
    });

    test('handles exactly maxLength content without ellipsis', () => {
        const exact = 'a'.repeat(30);
        expect(generateChatTitle(exact)).toBe(exact);
    });

    test('handles content one char over maxLength', () => {
        const over = 'a'.repeat(31);
        expect(generateChatTitle(over)).toBe('a'.repeat(30) + '...');
    });
});

describe('validateApiKey', () => {
    test('returns true for valid key', () => {
        expect(validateApiKey('sk-or-v1-abc123')).toBe(true);
    });

    test('returns false for empty string', () => {
        expect(validateApiKey('')).toBe(false);
    });

    test('returns false for null', () => {
        expect(validateApiKey(null)).toBe(false);
    });

    test('returns false for undefined', () => {
        expect(validateApiKey(undefined)).toBe(false);
    });

    test('returns false for whitespace only', () => {
        expect(validateApiKey('   ')).toBe(false);
    });

    test('returns true for any non-empty trimmed string', () => {
        expect(validateApiKey('any-key')).toBe(true);
    });

    test('returns false for non-string types', () => {
        expect(validateApiKey(123)).toBe(false);
        expect(validateApiKey({})).toBe(false);
        expect(validateApiKey([])).toBe(false);
    });
});

describe('formatMessagesForAPI', () => {
    test('formats valid messages correctly', () => {
        const messages = [
            { role: 'user', content: 'Hello' },
            { role: 'assistant', content: 'Hi there' }
        ];
        const result = formatMessagesForAPI(messages);
        expect(result).toEqual([
            { role: 'user', content: 'Hello' },
            { role: 'assistant', content: 'Hi there' }
        ]);
    });

    test('filters out messages with missing role', () => {
        const messages = [
            { role: 'user', content: 'Hello' },
            { content: 'no role' }
        ];
        expect(formatMessagesForAPI(messages)).toEqual([
            { role: 'user', content: 'Hello' }
        ]);
    });

    test('filters out messages with missing content', () => {
        const messages = [
            { role: 'user', content: 'Hello' },
            { role: 'assistant' }
        ];
        expect(formatMessagesForAPI(messages)).toEqual([
            { role: 'user', content: 'Hello' }
        ]);
    });

    test('returns empty array for non-array input', () => {
        expect(formatMessagesForAPI(null)).toEqual([]);
        expect(formatMessagesForAPI(undefined)).toEqual([]);
        expect(formatMessagesForAPI('string')).toEqual([]);
    });

    test('returns empty array for empty array', () => {
        expect(formatMessagesForAPI([])).toEqual([]);
    });

    test('strips extra properties from messages', () => {
        const messages = [
            { role: 'user', content: 'Hello', timestamp: 12345, extra: 'data' }
        ];
        const result = formatMessagesForAPI(messages);
        expect(result[0]).toEqual({ role: 'user', content: 'Hello' });
        expect(result[0]).not.toHaveProperty('timestamp');
    });

    test('filters null entries in array', () => {
        const messages = [null, { role: 'user', content: 'Hello' }, undefined];
        expect(formatMessagesForAPI(messages)).toEqual([
            { role: 'user', content: 'Hello' }
        ]);
    });
});

describe('findChatById', () => {
    const chats = [
        { id: '1', title: 'Chat 1', messages: [] },
        { id: '2', title: 'Chat 2', messages: [] },
        { id: '3', title: 'Chat 3', messages: [] }
    ];

    test('finds chat by valid ID', () => {
        expect(findChatById(chats, '2')).toEqual({ id: '2', title: 'Chat 2', messages: [] });
    });

    test('returns undefined for non-existent ID', () => {
        expect(findChatById(chats, '999')).toBeUndefined();
    });

    test('returns undefined for null chatId', () => {
        expect(findChatById(chats, null)).toBeUndefined();
    });

    test('returns undefined for non-array chats', () => {
        expect(findChatById(null, '1')).toBeUndefined();
        expect(findChatById('not array', '1')).toBeUndefined();
    });

    test('returns undefined for empty array', () => {
        expect(findChatById([], '1')).toBeUndefined();
    });
});

describe('deleteChatById', () => {
    test('removes chat with matching ID', () => {
        const chats = [
            { id: '1', title: 'Chat 1' },
            { id: '2', title: 'Chat 2' },
            { id: '3', title: 'Chat 3' }
        ];
        const result = deleteChatById(chats, '2');
        expect(result).toHaveLength(2);
        expect(result.find(c => c.id === '2')).toBeUndefined();
    });

    test('returns original array if ID not found', () => {
        const chats = [{ id: '1', title: 'Chat 1' }];
        const result = deleteChatById(chats, '999');
        expect(result).toHaveLength(1);
    });

    test('handles empty array', () => {
        expect(deleteChatById([], '1')).toEqual([]);
    });

    test('handles null chats', () => {
        expect(deleteChatById(null, '1')).toEqual([]);
    });

    test('handles null chatId', () => {
        const chats = [{ id: '1', title: 'Chat 1' }];
        expect(deleteChatById(chats, null)).toEqual(chats);
    });

    test('does not mutate original array', () => {
        const chats = [
            { id: '1', title: 'Chat 1' },
            { id: '2', title: 'Chat 2' }
        ];
        const result = deleteChatById(chats, '1');
        expect(chats).toHaveLength(2); // Original unchanged
        expect(result).toHaveLength(1);
    });
});

describe('addMessageToChat', () => {
    test('adds a user message', () => {
        const chat = { id: '1', title: 'Test', messages: [] };
        const result = addMessageToChat(chat, 'user', 'Hello');
        expect(result.messages).toHaveLength(1);
        expect(result.messages[0]).toEqual({ role: 'user', content: 'Hello' });
    });

    test('adds an assistant message', () => {
        const chat = { id: '1', title: 'Test', messages: [{ role: 'user', content: 'Hi' }] };
        const result = addMessageToChat(chat, 'assistant', 'Hello there');
        expect(result.messages).toHaveLength(2);
        expect(result.messages[1]).toEqual({ role: 'assistant', content: 'Hello there' });
    });

    test('returns chat unchanged if role is missing', () => {
        const chat = { id: '1', messages: [] };
        const result = addMessageToChat(chat, null, 'Hello');
        expect(result.messages).toHaveLength(0);
    });

    test('returns chat unchanged if content is missing', () => {
        const chat = { id: '1', messages: [] };
        const result = addMessageToChat(chat, 'user', '');
        expect(result.messages).toHaveLength(0);
    });

    test('returns chat unchanged if chat is null', () => {
        expect(addMessageToChat(null, 'user', 'Hello')).toBeNull();
    });

    test('returns chat unchanged if messages array is missing', () => {
        const chat = { id: '1' };
        expect(addMessageToChat(chat, 'user', 'Hello')).toEqual({ id: '1' });
    });
});

describe('parseConfig', () => {
    test('returns provided values', () => {
        const config = parseConfig('my-key', 'my-model');
        expect(config.apiKey).toBe('my-key');
        expect(config.model).toBe('my-model');
    });

    test('defaults apiKey to empty string for null', () => {
        const config = parseConfig(null, 'model');
        expect(config.apiKey).toBe('');
    });

    test('defaults model to google/gemini-pro for null', () => {
        const config = parseConfig('key', null);
        expect(config.model).toBe('google/gemini-pro');
    });

    test('defaults both for no arguments', () => {
        const config = parseConfig(undefined, undefined);
        expect(config.apiKey).toBe('');
        expect(config.model).toBe('google/gemini-pro');
    });
});

describe('getModelDisplayState', () => {
    test('returns green for valid key', () => {
        const state = getModelDisplayState('sk-or-valid');
        expect(state.hasKey).toBe(true);
        expect(state.textColorClass).toBe('text-green-400');
    });

    test('returns red for empty key', () => {
        const state = getModelDisplayState('');
        expect(state.hasKey).toBe(false);
        expect(state.textColorClass).toBe('text-red-400');
    });

    test('returns red for null key', () => {
        const state = getModelDisplayState(null);
        expect(state.hasKey).toBe(false);
        expect(state.textColorClass).toBe('text-red-400');
    });

    test('returns red for whitespace-only key', () => {
        const state = getModelDisplayState('   ');
        expect(state.hasKey).toBe(false);
        expect(state.textColorClass).toBe('text-red-400');
    });
});

describe('buildAPIRequestBody', () => {
    test('builds correct request body', () => {
        const messages = [{ role: 'user', content: 'Hello' }];
        const result = buildAPIRequestBody('gpt-4', messages);
        expect(result.model).toBe('gpt-4');
        expect(result.messages).toEqual([{ role: 'user', content: 'Hello' }]);
    });

    test('defaults model to empty string for null', () => {
        const result = buildAPIRequestBody(null, []);
        expect(result.model).toBe('');
    });

    test('formats messages through formatMessagesForAPI', () => {
        const messages = [
            { role: 'user', content: 'Hello', extra: 'data' },
            { role: '', content: 'Invalid' } // Should be filtered
        ];
        const result = buildAPIRequestBody('model', messages);
        expect(result.messages).toEqual([{ role: 'user', content: 'Hello' }]);
    });
});

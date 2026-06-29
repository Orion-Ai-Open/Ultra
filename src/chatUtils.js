/**
 * Chat utility functions extracted from index.html for testability.
 * These are pure/testable functions used by the Orion AI chat interface.
 */

/**
 * Escape HTML special characters to prevent XSS.
 * @param {string} str - The string to escape.
 * @returns {string} The escaped string.
 */
function escapeHTML(str) {
    return str.replace(/[&<>'"]/g,
        tag => ({
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            "'": '&#39;',
            '"': '&quot;'
        }[tag])
    );
}

/**
 * Create a new chat object with a unique ID.
 * @returns {object} A new chat object with id, title, and empty messages array.
 */
function createChatObject() {
    return {
        id: Date.now().toString(),
        title: 'New Conversation',
        messages: []
    };
}

/**
 * Generate a chat title from the first message content.
 * @param {string} content - The message content.
 * @param {number} maxLength - Maximum title length before truncation.
 * @returns {string} The generated title.
 */
function generateChatTitle(content, maxLength = 30) {
    if (!content || typeof content !== 'string') return 'New Conversation';
    return content.substring(0, maxLength) + (content.length > maxLength ? '...' : '');
}

/**
 * Validate an API key format (basic check for OpenRouter keys).
 * @param {string} apiKey - The API key to validate.
 * @returns {boolean} Whether the key appears valid.
 */
function validateApiKey(apiKey) {
    if (!apiKey || typeof apiKey !== 'string') return false;
    return apiKey.trim().length > 0;
}

/**
 * Format messages for the OpenRouter API.
 * @param {Array} messages - Array of {role, content} message objects.
 * @returns {Array} Formatted messages for API consumption.
 */
function formatMessagesForAPI(messages) {
    if (!Array.isArray(messages)) return [];
    return messages
        .filter(m => m && m.role && m.content)
        .map(m => ({
            role: m.role,
            content: m.content
        }));
}

/**
 * Find a chat by its ID in a list of chats.
 * @param {Array} chats - Array of chat objects.
 * @param {string} chatId - The ID to search for.
 * @returns {object|undefined} The found chat or undefined.
 */
function findChatById(chats, chatId) {
    if (!Array.isArray(chats) || !chatId) return undefined;
    return chats.find(c => c.id === chatId);
}

/**
 * Delete a chat from the list by ID.
 * @param {Array} chats - Array of chat objects.
 * @param {string} chatId - The ID of the chat to delete.
 * @returns {Array} New array without the deleted chat.
 */
function deleteChatById(chats, chatId) {
    if (!Array.isArray(chats) || !chatId) return chats || [];
    return chats.filter(c => c.id !== chatId);
}

/**
 * Add a message to a chat.
 * @param {object} chat - The chat object.
 * @param {string} role - The message role ('user' or 'assistant').
 * @param {string} content - The message content.
 * @returns {object} The updated chat object.
 */
function addMessageToChat(chat, role, content) {
    if (!chat || !chat.messages) return chat;
    if (!role || !content) return chat;
    chat.messages.push({ role, content });
    return chat;
}

/**
 * Parse and validate configuration from storage values.
 * @param {string|null} apiKey - Stored API key.
 * @param {string|null} model - Stored model name.
 * @returns {object} Configuration object with defaults.
 */
function parseConfig(apiKey, model) {
    return {
        apiKey: apiKey || '',
        model: model || 'google/gemini-pro'
    };
}

/**
 * Determine the CSS class for model display based on API key presence.
 * @param {string} apiKey - The current API key.
 * @returns {object} Object with textColor class info.
 */
function getModelDisplayState(apiKey) {
    const hasKey = !!apiKey && apiKey.trim().length > 0;
    return {
        hasKey,
        textColorClass: hasKey ? 'text-green-400' : 'text-red-400'
    };
}

/**
 * Build the request body for the OpenRouter API.
 * @param {string} model - The model identifier.
 * @param {Array} messages - The messages array.
 * @returns {object} The request body object.
 */
function buildAPIRequestBody(model, messages) {
    return {
        model: model || '',
        messages: formatMessagesForAPI(messages)
    };
}

// Export for testing
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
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
    };
}

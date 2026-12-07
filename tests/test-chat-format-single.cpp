#include "chat.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static common_chat_templates_ptr read_templates(const std::string & path) {
    std::ifstream fs(path, std::ios_base::binary);
    if (!fs.is_open()) {
        throw std::runtime_error("Failed to open template: " + path);
    }
    std::string source((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
    return common_chat_templates_init(nullptr, source);
}

static common_chat_msg message(const std::string & role, const std::string & content) {
    common_chat_msg msg;
    msg.role    = role;
    msg.content = content;
    return msg;
}

static std::string without_duplicate_separator(const std::string & past, const std::string & fragment) {
    if (!past.empty() && past.back() == '\n' && !fragment.empty() && fragment.front() == '\n') {
        return fragment.substr(1);
    }
    return fragment;
}

static void check_round_trip(const common_chat_templates_ptr & tmpls,
                             const common_chat_msg & system,
                             const common_chat_msg & user,
                             bool use_jinja,
                             bool enable_thinking,
                             bool multi_turn) {
    common_chat_templates_inputs inputs;
    inputs.messages              = { system, user };
    inputs.add_generation_prompt = true;
    inputs.use_jinja             = use_jinja;
    inputs.enable_thinking       = enable_thinking;
    const auto first_turn = common_chat_format_messages_ex(
        tmpls.get(), { system, user }, true, use_jinja, enable_thinking).prompt;
    if (first_turn.find("<|im_start|>system\n") == std::string::npos ||
        first_turn.find(user.content) == std::string::npos) {
        throw std::runtime_error("First-turn prompt is missing input content");
    }
    if (use_jinja && enable_thinking) {
        const std::string suffix = "<|im_start|>assistant\n<think>\n";
        if (first_turn.size() < suffix.size() ||
            first_turn.compare(first_turn.size() - suffix.size(), suffix.size(), suffix) != 0) {
            throw std::runtime_error("Thinking generation prompt is missing");
        }
    }
    if (!multi_turn) {
        return;
    }
    if (use_jinja && enable_thinking &&
        first_turn.find("Reasoning effort is set to xhigh.") == std::string::npos) {
        throw std::runtime_error("Bonsai reasoning instructions are missing");
    }

    auto assistant = message("assistant", "Hi there");
    assistant.reasoning_content = "I'm thinking";
    const auto follow_up = message("user", "How are you?");
    const auto assistant_prompt = common_chat_format_single_ex(
        tmpls.get(), { system, user }, assistant, false, use_jinja, enable_thinking);
    const auto follow_up_prompt = common_chat_format_single_ex(
        tmpls.get(), { system, user, assistant }, follow_up, true, use_jinja, enable_thinking);
    inputs.messages = { system, user, assistant, follow_up };
    const auto expected = common_chat_templates_apply(tmpls.get(), inputs).prompt;
    const auto actual   = first_turn + "I'm thinking\n</think>\n\nHi there<|im_end|>\n" +
        without_duplicate_separator(assistant_prompt, follow_up_prompt);
    if (expected != actual) {
        std::cerr << "EXPECTED:\n" << expected << "\nACTUAL:\n" << actual << '\n';
        throw std::runtime_error("Multi-turn prompt differs from full prompt");
    }
}

int main(int argc, char ** argv) {
    try {
        const std::string template_path = argc > 1 ? argv[1] : "models/templates/Qwen3.5-4B.jinja";
        const auto user = message("user", "Hello");
        for (const auto & content : {
                 std::string("You are a helpful assistant."),
                 std::string(" \nYou are a helpful assistant.\n "),
             }) {
            const auto system = message("system", content);
            const auto tmpls  = read_templates(template_path);
            check_round_trip(tmpls, system, user, true, true, argc > 2);
            check_round_trip(tmpls, system, user, false, false, false);
        }

        const auto broken = common_chat_templates_init(nullptr, "{{ raise_exception('boom') }}");
        bool caught = false;
        try {
            common_chat_format_single_ex(
                broken.get(), {}, message("system", "test"), false, true, true);
        } catch (const std::exception & e) {
            caught = std::string(e.what()).find("boom") != std::string::npos;
        }
        if (!caught) {
            throw std::runtime_error("Unrelated template exception was not propagated");
        }

        std::cout << "chat format-single tests passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

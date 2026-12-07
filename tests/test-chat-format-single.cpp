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
        if (first_turn.find("<|im_start|>assistant") == std::string::npos ||
            first_turn.find("<think>") == std::string::npos) {
            throw std::runtime_error("Thinking generation prompt is missing");
        }
    }
    if (!multi_turn) {
        return;
    }

    auto assistant = message("assistant", "Hi there");
    assistant.reasoning_content = "I'm thinking";
    const auto follow_up = message("user", "How are you?");
    const auto assistant_prompt = common_chat_format_single_ex(
        tmpls.get(), { system, user }, assistant, false, use_jinja, enable_thinking);
    const auto follow_up_prompt = common_chat_format_single_ex(
        tmpls.get(), { system, user, assistant }, follow_up, true, use_jinja, enable_thinking);
    inputs.chat_template_kwargs["preserve_reasoning"] = enable_thinking ? "true" : "false";
    inputs.messages = { system, user };
    inputs.add_generation_prompt = false;
    const auto past_prompt = common_chat_templates_apply(tmpls.get(), inputs).prompt;
    if (first_turn.size() < past_prompt.size() ||
        first_turn.compare(0, past_prompt.size(), past_prompt) != 0) {
        throw std::runtime_error("Generation prompt does not extend the past prompt");
    }
    const auto generation_prefix = first_turn.substr(past_prompt.size());
    if (assistant_prompt.size() < generation_prefix.size() ||
        assistant_prompt.compare(0, generation_prefix.size(), generation_prefix) != 0) {
        throw std::runtime_error("Assistant prompt does not extend the generation prefix");
    }
    const auto generated_output = assistant_prompt.substr(generation_prefix.size());

    inputs.messages = { system, user, assistant, follow_up };
    inputs.add_generation_prompt = true;
    const auto expected = common_chat_templates_apply(tmpls.get(), inputs).prompt;
    const auto actual   = first_turn + generated_output +
        without_duplicate_separator(assistant_prompt, follow_up_prompt);
    const auto expected_follow_up = common_chat_format_messages_ex(
        tmpls.get(), { follow_up }, true, use_jinja, enable_thinking).prompt;
    if (follow_up_prompt != expected_follow_up && follow_up_prompt != "\n" + expected_follow_up) {
        std::cerr << "EXPECTED FOLLOW-UP:\n" << expected_follow_up
                  << "\nACTUAL FOLLOW-UP:\n" << follow_up_prompt << '\n';
        throw std::runtime_error("Incremental follow-up prompt is incomplete");
    }
    if (expected.find(assistant.reasoning_content) != std::string::npos && expected != actual) {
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

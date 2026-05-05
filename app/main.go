package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/shared"
)

const (
	TOOL_CALL = "tool_calls"

	READ_TOOL_CALL_NAME          = "Read"
	READ_TOOL_CALL_FILE_PATH_ARG = "file_path"

	WRITE_TOOL_CALL_NAME          = "Write"
	WRITE_TOOL_CALL_FILE_PATH_ARG = "file_path"
	WRITE_TOOL_CALL_CONTENT_ARG   = "content"

	BASH_TOOL_CALL_NAME        = "Bash"
	BASH_TOOL_CALL_COMMAND_ARG = "command"
)

type (
	toolCallFn func(args map[string]any) string
)

type Agent struct {
	toolCallFns   map[string]toolCallFn
	toolCallSpecs []openai.ChatCompletionToolUnionParam
	apiKey        string
	baseUrl       string
	client        openai.Client
}

func NewAgent(apiKey, baseUrl string) *Agent {
	a := &Agent{
		apiKey:      apiKey,
		baseUrl:     baseUrl,
		toolCallFns: make(map[string]toolCallFn),
		client: openai.NewClient(
			option.WithAPIKey(apiKey),
			option.WithBaseURL(baseUrl)),
	}

	a.registerToolCallFn(READ_TOOL_CALL_NAME, ReadFileCallToolFn)
	a.registerToolCallFn(WRITE_TOOL_CALL_NAME, WriteFileCallToolFn)
	a.registerToolCallFn(BASH_TOOL_CALL_NAME, BashCallToolFn)
	a.registerToolCallSpec(ReadFileCallToolSpec())
	a.registerToolCallSpec(WriteFileCallToolSpec())
	a.registerToolCallSpec(BashCallToolSpec())

	return a
}

func (a *Agent) registerToolCallFn(name string, fn toolCallFn) {
	a.toolCallFns[name] = fn
}

func (a *Agent) registerToolCallSpec(spec openai.ChatCompletionToolUnionParam) {
	a.toolCallSpecs = append(a.toolCallSpecs, spec)
}

func (a *Agent) PromptToChatCompletionParams(
	prompt string) openai.ChatCompletionNewParams {
	return openai.ChatCompletionNewParams{
		Model: "anthropic/claude-haiku-4.5",
		Messages: []openai.ChatCompletionMessageParamUnion{
			{
				OfUser: &openai.ChatCompletionUserMessageParam{
					Content: openai.ChatCompletionUserMessageParamContentUnion{
						OfString: openai.String(prompt),
					},
				},
			},
		},
		Tools: a.toolCallSpecs,
	}
}

func (a *Agent) SendPrompt(
	ctx context.Context,
	params openai.ChatCompletionNewParams,
	opts ...option.RequestOption) (*openai.ChatCompletion, error) {

	resp, err := a.client.Chat.Completions.New(ctx, params, opts...)
	if err != nil {
		return nil, err
	}

	if len(resp.Choices) == 0 {
		panic("No choices in response")
	}

	if resp.Choices[0].FinishReason == TOOL_CALL {
		return a.agentLoop(ctx, resp, params)
	}

	return resp, err
}

func (a *Agent) agentLoop(
	ctx context.Context,
	cc *openai.ChatCompletion,
	params openai.ChatCompletionNewParams) (*openai.ChatCompletion, error) {
	if cc.Choices[0].FinishReason == "stop" {
		return cc, nil
	}

	toolCalls := cc.Choices[0].Message.ToolCalls

	params.Messages = append(params.Messages, cc.Choices[0].Message.ToParam())
	for _, tc := range toolCalls {
		var args map[string]any
		json.Unmarshal([]byte(tc.Function.Arguments), &args)
		fn := a.toolCallFns[tc.Function.Name]
		content := fn(args)
		params.Messages = append(params.Messages, openai.ToolMessage(content, tc.ID))
	}

	cc, err := a.client.Chat.Completions.New(ctx, params)
	if err != nil {
		return nil, err
	}

	if cc.Choices[0].FinishReason == TOOL_CALL {
		return a.agentLoop(ctx, cc, params)
	}

	return cc, nil
}

func ReadFileCallToolSpec() openai.ChatCompletionToolUnionParam {
	fps := shared.FunctionParameters{
		"type": "object",
		"properties": map[string]any{
			READ_TOOL_CALL_FILE_PATH_ARG: map[string]any{
				"type":        "string",
				"description": "The path to the file to read",
			},
		},
		"required": []string{READ_TOOL_CALL_FILE_PATH_ARG},
	}
	fdp := shared.FunctionDefinitionParam{
		Name: READ_TOOL_CALL_NAME,
		Description: param.Opt[string]{
			Value: "Read and return the contents of a file",
		},
		Parameters: fps,
	}
	ftp := &openai.ChatCompletionFunctionToolParam{
		Type:     "function",
		Function: fdp,
	}
	return openai.ChatCompletionToolUnionParam{
		OfFunction: ftp,
	}
}

func WriteFileCallToolSpec() openai.ChatCompletionToolUnionParam {
	fps := shared.FunctionParameters{
		"type": "object",
		"properties": map[string]any{
			WRITE_TOOL_CALL_FILE_PATH_ARG: map[string]any{
				"type":        "string",
				"description": "The path to the file to write to",
			},
			WRITE_TOOL_CALL_CONTENT_ARG: map[string]any{
				"type":        "string",
				"description": "The content to write to the file",
			},
		},
		"required": []string{
			WRITE_TOOL_CALL_FILE_PATH_ARG,
			WRITE_TOOL_CALL_CONTENT_ARG,
		},
	}
	fdp := shared.FunctionDefinitionParam{
		Name: WRITE_TOOL_CALL_NAME,
		Description: param.Opt[string]{
			Value: "Write content to a file",
		},
		Parameters: fps,
	}
	ftp := &openai.ChatCompletionFunctionToolParam{
		Type:     "function",
		Function: fdp,
	}
	return openai.ChatCompletionToolUnionParam{
		OfFunction: ftp,
	}
}

func BashCallToolSpec() openai.ChatCompletionToolUnionParam {
	fps := shared.FunctionParameters{
		"type": "object",
		"properties": map[string]any{
			BASH_TOOL_CALL_COMMAND_ARG: map[string]any{
				"type":        "string",
				"description": "The command to execute",
			},
		},
		"required": []string{
			BASH_TOOL_CALL_COMMAND_ARG,
		},
	}
	fdp := shared.FunctionDefinitionParam{
		Name: BASH_TOOL_CALL_NAME,
		Description: param.Opt[string]{
			Value: "Execute a shell command",
		},
		Parameters: fps,
	}
	ftp := &openai.ChatCompletionFunctionToolParam{
		Type:     "function",
		Function: fdp,
	}
	return openai.ChatCompletionToolUnionParam{
		OfFunction: ftp,
	}
}

func ReadFileCallToolFn(args map[string]any) string {
	filePath, ok := args[READ_TOOL_CALL_FILE_PATH_ARG].(string)
	if !ok {
		fmt.Fprintf(os.Stderr, "error: invalid argument type\n")
		return ""
	}
	content, err := os.ReadFile(filePath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return ""
	}
	return string(content)
}

func WriteFileCallToolFn(args map[string]any) string {
	filePath, ok := args[WRITE_TOOL_CALL_FILE_PATH_ARG].(string)
	if !ok {
		fmt.Fprintf(os.Stderr, "error: invalid argument type\n")
		return ""
	}
	content, ok := args[WRITE_TOOL_CALL_CONTENT_ARG].(string)
	if !ok {
		fmt.Fprintf(os.Stderr, "error: invalid argument type\n")
		return ""
	}
	err := os.WriteFile(filePath, []byte(content), 0644)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return ""
	}
	return "File written successfully"
}

func BashCallToolFn(args map[string]any) string {
	command, ok := args[BASH_TOOL_CALL_COMMAND_ARG].(string)
	if !ok {
		fmt.Fprintf(os.Stderr, "error: invalid argument type\n")
		return ""
	}
	output, err := exec.Command("sh", "-c", command).Output()
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return ""
	}
	return string(output)
}

func main() {
	var prompt string
	flag.StringVar(&prompt, "p", "", "Prompt to send to LLM")
	flag.Parse()

	if prompt == "" {
		panic("Prompt must not be empty")
	}

	apiKey := os.Getenv("OPENROUTER_API_KEY")
	baseUrl := os.Getenv("OPENROUTER_BASE_URL")
	if baseUrl == "" {
		baseUrl = "https://openrouter.ai/api/v1"
	}

	if apiKey == "" {
		panic("Env variable OPENROUTER_API_KEY not found")
	}

	agent := NewAgent(apiKey, baseUrl)

	params := agent.PromptToChatCompletionParams(prompt)
	resp, err := agent.SendPrompt(context.Background(), params)
	content := resp.Choices[0].Message.Content

	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}

	fmt.Print(content)
}

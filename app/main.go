package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/shared"
)

const (
	TOOL_CALL = "tool_calls"

	READ_TOOL_CALL_NAME          = "Read"
	READ_TOOL_CALL_FILE_PATH_ARG = "file_path"
)

type (
	toolCallFn func(args map[string]any) string
)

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

	callToolFns := make(map[string]toolCallFn)
	callToolFns[READ_TOOL_CALL_NAME] = ReadFileCallToolFn

	rts := ReadFileCallToolSpec()
	client := openai.NewClient(option.WithAPIKey(apiKey), option.WithBaseURL(baseUrl))
	params := openai.ChatCompletionNewParams{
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
		Tools: []openai.ChatCompletionToolUnionParam{rts},
	}

	resp, err := client.Chat.Completions.New(context.Background(), params)

	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	if len(resp.Choices) == 0 {
		panic("No choices in response")
	}

	if resp.Choices[0].FinishReason == TOOL_CALL {
		for _, tc := range resp.Choices[0].Message.ToolCalls {
			fmt.Printf("%+v\n", tc)
			var args map[string]any
			json.Unmarshal([]byte(tc.Function.Arguments), &args)
			fn := callToolFns[tc.Function.Name]
			content := fn(args)
			fmt.Printf("Content: %s\n", content)
			params.Messages = append(params.Messages, openai.ToolMessage(content, tc.ID))
		}
	}

	resp, err = client.Chat.Completions.New(context.Background(), params)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}

	if resp.Choices[0].FinishReason == TOOL_CALL {
		for _, tc := range resp.Choices[0].Message.ToolCalls {
			fmt.Printf("%+v\n", tc)
			var args map[string]any
			json.Unmarshal([]byte(tc.Function.Arguments), &args)
			fn := callToolFns[tc.Function.Name]
			content := fn(args)
			fmt.Printf("Content: %s\n", content)
			params.Messages = append(params.Messages, openai.ToolMessage(content, tc.ID))
		}
	}

	fmt.Print(resp.Choices[0].Message.Content)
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

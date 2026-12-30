"""Phase 0: can the container's mistral_common and vLLM 0.30 encode Nano's requests?

    singularity exec -B /pfs $IMAGE python tok_check.py <checkpoint>/tekken.json
"""
import sys, importlib.metadata as md
print("mistral_common", md.version("mistral_common"), "vllm", md.version("vllm"))
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
path = sys.argv[1]
tok = MistralTokenizer.from_file(path)
print("tokenizer", type(tok.instruct_tokenizer).__name__, tok.instruct_tokenizer.tokenizer.version)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.messages import UserMessage
for eff in ["low", "high", "max", "medium", None, "none"]:
    try:
        kw = {} if eff is None else {"reasoning_effort": eff}
        req = ChatCompletionRequest(messages=[UserMessage(content="hi")], **kw)
        out = tok.encode_chat_completion(req)
        print("effort", eff, "ok", tok.decode(out.tokens, special_token_policy="keep")[:200].replace("\n", "|"))
    except Exception as e:
        print("effort", eff, "FAIL", type(e).__name__, str(e)[:200])
try:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest as V
    f = V.model_fields["reasoning_effort"]; print("vllm reasoning_effort annotation:", f.annotation)
except Exception as e:
    print("vllm protocol", type(e).__name__, e)

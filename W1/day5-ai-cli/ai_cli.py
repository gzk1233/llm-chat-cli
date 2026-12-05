import argparse
import json
import logging.config
from storage import load_history, save_history, trim, save_failure
import config

from logging_setup import setup_logging
from llm import LLMClient, UpstreamError
from prompts import SYSTEM_PROMPT, build_json_messages, validate

log = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    # 总解析器 prog：帮助文档里显示的程序名 description；帮助文档显示的说明文字
    ap = argparse.ArgumentParser(prog="ai-cli", description="DeepSeek 命令行助手")
    # 添加参数规则 短选项、长选项、开关、提示
    ap.add_argument("-v", "--verbose", action="store_true", help="打印调试日志")
    # 子命令容器 解析完成后，子命令名字会放到args.cmd  必须提供子命令
    sub = ap.add_subparsers(dest="cmd", required=True)  # required默认是False

    # 子命令chat 可选项--session --model
    p_chat = sub.add_parser("chat", help="进入多轮对话")
    p_chat.add_argument("--session", default="default", help="会话名，用于续聊")  # --表示可选参数
    p_chat.add_argument("--model", default=None, help="覆盖默认模型")

    p_ask = sub.add_parser("ask", help="单次提问")
    p_ask.add_argument("question", nargs="+", help="问题，可以带空格")  # 位置参数 +表示可多个词

    p_json = sub.add_parser("json", help="结构化输出")
    p_json.add_argument("question", nargs="+", help="问题")
    return ap


def cmd_chat(args, cfg):
    client = LLMClient(cfg)
    history = load_history(args.session)
    system = {"role": "system", "content": SYSTEM_PROMPT}
    log.info("session=%s 恢复 %d 条历史", args.session, len(history))

    while True:
        try:
            q = input("\n 你 > ").strip()
        except (EOFError, KeyboardInterrupt):  # 边界：Ctrl+D / Ctrl+C
            print()
            break
        if not q:
            continue
        if q.lower() in ("/exit", "/quit","exit","quit"):
            break
        if q == "/clear":
            history.clear()
            save_history(args.session, history)
            print("已清空")
            continue

        history.append({"role": "user", "content": q})
        msgs = [system] + trim(history, cfg.max_turns)
        reply = []
        print("AI > ", end="", flush=True)
        try:
            for piece in client.stream_chat(msgs):
                print(piece, end="", flush=True)
                reply.append(piece)
        except UpstreamError as e:
            log.error("调用失败：%s", e)
            history.pop()  # 失败就撤回这条 user，保持历史干净
            print("\n[失败] 请重试")
            continue
        text = "".join(reply)
        history.append({"role": "assistant", "content": text})
        save_history(args.session, trim(history, cfg.max_turns))  # 每轮都存，别等退出
        print()
    return 0


def cmd_ask(args, cfg):
    question = " ".join(args.question)  # nargs="+" 拿到的是 list
    log.info("ask: %d 字", len(question))
    client = LLMClient(cfg)
    try:
        for piece in client.stream_chat([{"role": "user", "content": question}]):
            print(piece, end="", flush=True)
    except UpstreamError as e:
        log.error("调用失败：%s", e)
        return 4
    print()
    return 0

# json必须完整才能解析，所以非流式更好
def cmd_json(args, cfg):
    question = " ".join(args.question)
    client = LLMClient(cfg)
    try:
        raw = client.chat(build_json_messages(question), json_mode=True)
    except UpstreamError as e:
        log.error("调用失败：%s", e)
        return 4
    err, new_raw = validate(raw)
    if err:
        save_failure(question, raw, err)
        log.error("输出不合格：%s", err)
        print(raw[:300])
        return 1
    print(json.dumps(json.loads(new_raw), ensure_ascii=False, indent=2))
    return 0

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)  # 参数错误时自动 exit(2)
    setup_logging(args.verbose)
    try:
        cfg = config.load_config()  # 可能 SystemExit
    except SystemExit as e:
        log.error("%s", e)
        return 3
    handlers = {"chat": cmd_chat, "ask": cmd_ask, "json": cmd_json}
    return handlers[args.cmd](args, cfg)


if __name__ == "__main__":
    raise SystemExit(main()) # SystemExit正常终止，附带退出码

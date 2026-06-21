import asyncio
from LangGraphAgent import make_graph, AIClass
from ToolsAgent import build_action_tools, build_search_tools
from RustPlusBot import RustBot


async def main():
    
    bot = RustBot()

    action_tools = build_action_tools(bot)
    search_tools = build_search_tools(bot)

    graph = make_graph(action_tools, search_tools)
    ai = AIClass(graph)

    bot.set_ai(ai)
    
    graph.get_graph().print_ascii()

    await bot.start()


if __name__ == '__main__':
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nstop")

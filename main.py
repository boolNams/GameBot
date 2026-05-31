SERVER_INFO_FILENAME = "server.json"


import asyncio
from LangGraphAgent import make_graph, AIClass
from ToolsAgent import build_open_turrets_tool, build_search_item_tool
from RustPlusBot import RustBot


async def main():
    
    bot = RustBot(SERVER_INFO_FILENAME)

    open_turrets_tool = build_open_turrets_tool(bot)
    search_item_tool = build_search_item_tool(bot)

    graph = make_graph(open_turrets_tool, search_item_tool)
    ai = AIClass(graph)

    bot.set_ai(ai)

    await bot.start()


if __name__ == '__main__':
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nstop")

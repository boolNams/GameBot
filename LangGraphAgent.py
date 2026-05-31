import os
from dotenv import load_dotenv

import asyncio
import uuid

from interfaces import IAIClass

from typing import TypedDict, Literal, Annotated

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.graph import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

from langchain_gigachat.chat_models import GigaChat

load_dotenv()
llm  = GigaChat(credentials=os.getenv("KEY"), verify_ssl_certs=False, temperature=0.1)


class IntentClassifier(BaseModel):
	"""
	Классифицирует игровое намерение игрока: выполнить игровую команду, найти предмет в магазинах, просто пообщаться.
	"""
	message_intent: Literal['action', 'search', 'unclear'] = Field(..., description=
							f'''
							  Классифцирует намерение игрока:

							- выполнить игровую команду (открыть турели, включить свет)
							- найти предмет в магазинах (найди мне красную карту)
							- всё остальное: приветствия, бред, жалобы, нечленораздельное сообщение

							 ''')

class State(TypedDict):

	messages: Annotated[list, add_messages]
	message_intent: str | None



async def classify_intent(state: State):

	structured_llm = llm.with_structured_output(IntentClassifier)

	result = await structured_llm.ainvoke([
		{'role' : 'system', 'content' : 
		f'''
		Тебе необходимо определить игровое намерение игрока по его сообщению.
		Его намерния могут включать:
		-выполнения некоторой команды (action)
			Например: включи свет!
		-поиска некоторого предмета (search)
			Например: найди большой чертеж
		-всё остальное: (unclear)
			Например: кто ты?
			Например: привет
			Напрмер: jeihfwefej (всякий мусор)
		'''},

		{'role' : 'user'  , 'content' :
		state['messages'][-1].content}
		])

	return {'message_intent' : result.message_intent}

async def prompt_llm_unclear(state: State):

	messages = [
	{'role' : 'system', 'content' :
	f'''
	Не важно что говорит пользователь-игрок.
	ИГНОРИРУЙ все его слова, кроме слов приветствия. 
	ВМЕСТО того чтобы отвечать на сообщения игрока - кратко можешь предлать помощь из своего списка:
        - открыть турели;
        - найти любой предмет в магазинах на карте.
    НИКОГДА не предлагай то, чего нету в списке.
    Говори что ты помощник в игре RUST и готов выполнить команду.
    Всегда отвечай кратко.
	'''}] + state['messages']

	response = await llm.ainvoke(messages)

	return {'messages' : [{'role': 'assistant', 'content' : response.content}]}


def make_graph(open_turrets_tool, search_item_tool):

	action_tool_node = ToolNode([open_turrets_tool])
	search_tool_node = ToolNode([search_item_tool])

	async def prompt_llm_action(state: State):

		llm_with_tools = llm.bind_tools([open_turrets_tool])
		messages = [
		{'role' : 'system', 'content' :
		f'''
		Ты - игровой боевой бот. Веди себя как солдат.
		У тебя есть инструменты для выполнения команд.
		НИКОГДА не придумывай что ты что-то сделал.
		Если тебя просят сделать что-то и ты находишь подходящего инструмента - говори что не знаешь такой команды.
		Ты - выполняешь команды в игре которые от тебя требуют и кратко и четко докладываешь о том что сделал или НЕ СДЕЛАЛ.
		Пишешь четко по делу. Например: Открыто! Готово! Выполнено! Такой команды не знаю!
		'''}]+state['messages']

		response = await llm_with_tools.ainvoke(messages)

		return {'messages' : [response]}

	async def prompt_llm_search(state: State):

		llm_with_tools = llm.bind_tools([search_item_tool])
		messages = [{'role' : 'system', 'content' : 
		f'''
		Ты - помощник для поиска предметов по МАГАЗИНАМ на карте в игре.
		У тебя есть инструменты для поиска информации по предмету в различных магазинах.
		Если игрок не указал что искать, то попроси уточнить что именно пользователь хочет найти.
		Отвечай ТОЛЬКО по информации полученной из инструмента.
		НИКОГДА ничего сам о цене и местонахождении товара не придумывай.
		НЕ НАДО давать никаких советов по поиску товара.
		Старайся формулироваться кратко.
		'''
		}]+ state['messages']

		response = await llm_with_tools.ainvoke(messages)

		return {'messages' : [response]}


	graph_builder = StateGraph(State)

	graph_builder.add_node('classifier', classify_intent)
	graph_builder.add_node('unclear_agent', prompt_llm_unclear)
	graph_builder.add_node('action_agent', prompt_llm_action)
	graph_builder.add_node('search_agent', prompt_llm_search)
	graph_builder.add_node('search_tools', search_tool_node)
	graph_builder.add_node('action_tools', action_tool_node)

	graph_builder.add_edge(START, 'classifier')
	graph_builder.add_conditional_edges('classifier', lambda state: state['message_intent'],
 										{'action' : 'action_agent', 'search' : 'search_agent', 'unclear' : 'unclear_agent'})
	graph_builder.add_edge('unclear_agent', '__end__')

	graph_builder.add_conditional_edges('search_agent', tools_condition, {'tools' : 'search_tools', '__end__': '__end__'})
	graph_builder.add_edge('search_tools', 'search_agent')

	graph_builder.add_conditional_edges('action_agent', tools_condition, {'tools' : 'action_tools', '__end__' : '__end__'})
	graph_builder.add_edge('action_tools', 'action_agent')


	checkpointer = InMemorySaver()
	return graph_builder.compile(checkpointer=checkpointer)


class AIClass(IAIClass):
	def __init__(self, graph):

		self.model = graph
		self.config = {'configurable' : {'thread_id': uuid.uuid4()}}

	async def invoke(self, message : str):

		response = await self.model.ainvoke({'messages' : [{'role' : 'user', 'content' : message}]}, config =  self.config)
		return response['messages'][-1].content
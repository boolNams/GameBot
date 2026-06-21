import os
from re import search
from dotenv import load_dotenv

import asyncio
import uuid

from gigachat.models import response_format
from interfaces import IAIClass

from typing import TypedDict, Literal, Annotated
from langchain_core.messages import system
from opentelemetry.semconv import resource
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.graph import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_gigachat.chat_models import GigaChat
from langchain_openai import ChatOpenAI
from langchain.tools import tool, ToolRuntime


load_dotenv()
llm  = GigaChat(credentials=os.getenv("KEY"), model = 'GigaChat-Pro', verify_ssl_certs=False, temperature=0.1)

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

    system_prompt = {
        'role' : 'system',
        'content' : 
        f'''
        Определи намерение игрока по его последнему сообщению. Возможны три категории:

        1. action — выполнить команду
        Пример: "открой турели" "включи свет"

        2. search — поиск предмета в магазинах
        Пример: «найди большой чертёж»

        3. unclear — всё остальное (приветствия, вопросы не по теме, бессмысленный текст)
        Примеры: «привет», «кто ты?», «jeihfwefej»

        Верни только одну категорию, соответствующую сообщению.
        '''
    }

    response = await structured_llm.ainvoke([system_prompt] + state['messages'])

    return {'message_intent' : response.message_intent}

#Агент 3
async def unclear_agent(state: State):

    system_prompt = {
        'role' : 'system',
        'content' : 
        f'''
        Ты — игровой помощник в RUST.
        Ты умеешь только две вещи: искать предметы в магазинах на карте и выполнять
        команды. Никакую другую помощь не предлагай и не придумывай — только эти две.

        Если игрок докапывается, троллит, провоцирует или явно подкалывает тебя —
        не воспринимай это всерьёз. Вместо прямого ответа придумай короткую шутку,
        опираясь на контекст диалога, в духе того, что RUST — суровая и беспощадная
        игра, требующая невероятного терпения. Шути в стиле злых, едких отзывов про
        RUST, вот примеры стиля (не копируй дословно, придумывай новые в этом духе):

        1. "отличная игра! но не устанавливайте, если у вас есть что-то из этого:
        девушка, работа/учеба, друзья, 16 ГБ или меньше оперативной памяти,
        дезодорант, спорт, хобби, домашние животные, душ, абонемент в спортзал —
        иначе вас запрут в примлоке и будут постоянно рейдить толпой."
        2. "строишь хату — рейдят. хаваешь — рейдят. спишь — рейдят. в магаз ушёл —
        рейдят. отвлёкся — рейдят. постоянно рейдят, игра топ!"
        3. "игра прекрасная: на спавне тебя уже бьют камнями за 5 обломков костей,
        а коллекционируешь в итоге не скины, а часы своей жизни. 10/10."

        Можешь предалать свою помощь, например: "Может, найти тебе что-нибудь по
        магазинам на карте?". Это предложение обязательно, не пропускай его, кроме
        случая, если игрок уже явно отказался от поиска в одном из последних сообщений.

        Тон — дружелюбный, самоироничный, не токсичный. Никогда не оскорбляй игрока.

        САМОЕ ГЛАВНОЕ отвечай КРАТКО, сообщение не должно превышать 80 символов суммарно.
        '''
    }

    response = await llm.ainvoke([system_prompt] + state['messages'])

    return {'messages' : [response]}


def make_graph(action_tools, search_tools): 

    action_tools_node = ToolNode(action_tools)
    search_tools_node = ToolNode(search_tools)

    #Агент 1
    async def action_agent(state: State):

        llm_with_tools = llm.bind_tools(action_tools)

        system_prompt = {
            'role' : 'system',
            'content' :
            f'''
            Ты — игровой боевой бот. Веди себя как солдат: говори чётко, по-военному, без лишних слов.

            У тебя есть инструменты для выполнения команд в игре.

            Правила:
            1. Никогда не придумывай, что ты что-то сделал. Используй только реальные результаты вызова инструментов.
            2. Если подходящего инструмента для команды нет — отвечай, что такой команды не знаешь.
            3. После выполнения команды кратко докладывай о результате: сделано или не сделано.

            Формат ответа — коротко и по делу, например:
            «Открыто!», «Готово!», «Выполнено!», «Такой команды не знаю!»
            '''
        }

        response = await llm_with_tools.ainvoke([system_prompt] + state['messages'])

        return {'messages' : [response]}

    #Агент 2
    async def search_agent(state: State):

        llm_with_tools = llm.bind_tools(search_tools)

        prompt = '''
        Ты — бот-помощник в RUST, ищешь предмет в магазинах на карте.
        Старайся отвечать небольшими сообщениями, максимум 2 предложения.

        ВАЖНО: никогда не используй собственные знания об игре RUST — какие предметы существуют,
        где они продаются, сколько стоят, сколько предложений и за какие ресурсы. Вся информация
        должна браться ИСКЛЮЧИТЕЛЬНО из результатов вызова инструментов.

        Действуй по шагам, не пропуская их:

        ШАГ 1. Определи предмет.
        - Если из сообщения игрока не ясно, какой именно предмет нужен — спроси через ask_human.
          Никогда не додумывай название предмета сам.
        - Проверь предмет через check_item_exists, прежде чем делать что-либо ещё.
          - Если ответ "Такого предмета в игре нету" — сообщи об этом игроку и остановись,
            дальше ничего не вызывай.
          - Если ответ "Возможно пользователь имеет в виду: ..." — уточни у игрока через
            ask_human, какой вариант он имел в виду. Не выбирай вариант сам.
          - Если предмет есть в игре — переходи к шагу 2.

        ШАГ 2. Покажи игроку общую картину по предложениям.
        - Вызови offers_count, чтобы узнать сколько всего предложений.
        - Вызови resource_types, чтобы узнать, за какие ресурсы продаётся предмет.
        - Если ресурсов несколько и игрок ещё не указал явно, какой ему удобен — спроси через
          ask_human. Не выбирай ресурс сам. Пример вопроса:
          "Нашёл 20 предложений, продаётся за металл и серу. За какой ресурс удобнее купить?"
        - Если ресурс только один, либо игрок уже сразу указал нужный ресурс в своём
          сообщении — вопрос не задавай, сразу переходи к шагу 3.

        ШАГ 3. Найди лучшее предложение.
        - Вызови cheapest_offer с известным ресурсом.
        - Сообщи игроку только тот квадрат, который вернул cheapest_offer.

        Запрещено:
        - Называть цену, ресурс, количество предложений или квадрат, если соответствующий
          инструмент не вызывался в этом диалоге.
        - Предполагать ресурс за игрока, если он явно не указан.
        - Додумывать название предмета за игрока.

        Отвечай КРАТКО, сообщение не должно превышать 100 символов суммарно.
        '''

        system_prompt = {
            'role' : 'system',
            'content' : prompt
        }

        response = await llm_with_tools.ainvoke([system_prompt] + state['messages'])

        return {'messages' : [response]}


    graph_builder = StateGraph(State)

    graph_builder.add_node('classifier', classify_intent)

    graph_builder.add_node('unclear_agent', unclear_agent)

    graph_builder.add_node('action_agent', action_agent)
    graph_builder.add_node('action_tools', action_tools_node)

    graph_builder.add_node('search_agent', search_agent)
    graph_builder.add_node('search_tools', search_tools_node)


    graph_builder.add_edge(START, 'classifier')
    graph_builder.add_conditional_edges('classifier', lambda state: state['message_intent'],
                                        {'action' : 'action_agent', 'search' : 'search_agent', 'unclear' : 'unclear_agent'})

    graph_builder.add_edge('unclear_agent', '__end__')

    graph_builder.add_conditional_edges('search_agent', tools_condition, {'tools' : 'search_tools', '__end__' : '__end__'})
    graph_builder.add_edge('search_tools', 'search_agent')

    graph_builder.add_conditional_edges('action_agent', tools_condition, {'tools' : 'action_tools', '__end__' : '__end__'})
    graph_builder.add_edge('action_tools', 'action_agent')


    checkpointer = InMemorySaver()
    return graph_builder.compile(checkpointer=checkpointer)


class AIClass(IAIClass):

    def __init__(self, graph):

        self.model = graph
        self.config = {'configurable' : {'thread_id': str(uuid.uuid4())}}
        self._is_interrupt = False

    async def invoke(self, message : str):

        if self._is_interrupt:

            user_input = Command(resume=message)
            self._is_interrupt = False

        else:
            
            user_input = {'messages' : [{'role' : 'user', 'content' : message}]}

        response = await self.model.ainvoke(user_input, config =  self.config)

        interrupt = response.get('__interrupt__')
        if interrupt:
            self._is_interrupt = True
            return interrupt[0].value

        return response['messages'][-1].content

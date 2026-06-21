from interfaces import IRustPlusBot

import json
import os

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.messages import ToolMessage
from langchain_gigachat.embeddings import GigaChatEmbeddings

from langchain.tools import tool, ToolRuntime
from langgraph.types import interrupt

from typing import TypedDict

from rapidfuzz import process, fuzz

 
with open('items_names.json', 'r', encoding = 'utf-8') as file:
    items_names = json.load(file)

items_names_reversed = {value: key for key, value in items_names.items()}

documents = [Document(page_content = name, metadata = {'source' : 'items_names.json', 'KeyWord' : items_names[name]}) for name in items_names]

vectorstore = Chroma.from_documents(
    documents,
    embedding = GigaChatEmbeddings(
    credentials=os.getenv("KEY"), scope="GIGACHAT_API_PERS", verify_ssl_certs=False
    ),
)



def build_action_tools(RustPlusBot : IRustPlusBot):

    @tool
    async def turrets_tool(isOpen : bool):
        '''
        Игровая команда: открыть или закрыть турели.

        Вызывай эту функцию, когда нужно изменить состояние турелей.

        Возвращает строку с результатом выполнения команды.

        Args:
            isOpen (bool): True — открыть турели, False — закрыть турели.
        '''
        return await RustPlusBot.open_turrets(isOpen)


    return [turrets_tool]



def build_search_tools(RustPlusBot : IRustPlusBot):


    async def get_item_info(item_name : str) -> list[dict]:

        '''
        Вспомогательная функция для получения информации о предмете через RustAPI
        '''

        doc = vectorstore.similarity_search(item_name, k =1)[0]
        KeyWord = doc.metadata['KeyWord']
        info = await RustPlusBot.search_item(KeyWord)

        for shop in info:
            shop['Ресурс'] = items_names_reversed.get(shop['Ресурс'], shop['Ресурс'])

        return info

    @tool
    async def ask_human(question : str) -> str:
        '''
        Задать вопрос пользователю, если требуется какое-то уточнение.
        '''
        return interrupt(question)


    @tool
    async def offers_count(item_name : str) -> str:
        '''
        Вызывай этот инструмент если нужно узнать количество предложений на карте по данному предмету

        Возвращает количетсво предложений

        Args:
        item_name - имя предмета который ищем
        '''
        info = await get_item_info(item_name)

        return str(len(info))

    @tool 
    async def resource_types(item_name : str) -> str:
        '''
        Вызывай этот инструмент если нужно узнать за какие виды ресурсов продается предмет

        Возвращает все виды ресурсов за которые продается данный предмет

        Args:
        item_name - имя предмета который ищем
        '''
        info = await get_item_info(item_name)

        return ', '.join({shop['Ресурс'] for shop in info})

    @tool
    async def cheapest_offer(item_name : str, resource : str) -> str:
        '''
        Вызывай этот инструмент если нужно узнать где находится (в каком квадрате) самый дешевый магазин который продает предмет за resource

        Возвращает квадрат-месторасположение магазина

        Args:
        item_name - имя предмета который ищем (товар)
        resource - тип ресурса за который пользователь хочет купить товар
        '''
        info = await get_item_info(item_name)

        offers = [shop for shop in info if shop['Ресурс'] == resource]
        cheapest = min(offers, key = lambda shop: shop['Цена'])['Квадрат']

        return cheapest

    @tool
    async def check_item_exists(item_name : str) -> str:
        '''
        Проверяет, есть ли в игре такой предмет.

        Возвращает инфомарцию о существовании предмета

        -Такой предмет в игре есть
        -Такого предмета в игре нету
        -Возможно пользователь имеет в виду: (предмет)

        Args:
        item_name - имя предмета который ищем
        '''

        ITEMS_NAMES = list(items_names.keys())

        matches = process.extract(item_name, ITEMS_NAMES, scorer=fuzz.WRatio, limit=5) 

        strong = [m for m in matches if m[1] >= 90]
        if strong:
            return 'Такой предмет в игре есть'

        plausible = [m for m in matches if m[1] >= 75]
        if not plausible:
            return 'Такого предмета в игре нету'

        top = max(plausible, key=lambda m: m[1])

        return f'Возможно пользователь имеет в виду: {top}'

    return [
        ask_human,
        offers_count,
        resource_types,
        cheapest_offer,
        check_item_exists,
    ]
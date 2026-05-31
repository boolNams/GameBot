from langchain.tools import tool
from interfaces import IRustPlusBot

import json
import os

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_gigachat.embeddings import GigaChatEmbeddings

 
with open('items_names.json', 'r', encoding = 'utf-8') as file:
    items_names = json.load(file)

documents = [Document(page_content = name, metadata = {'source' : 'items_names.json', 'KeyWord' : items_names[name]}) for name in items_names]

vectorstore = Chroma.from_documents(
    documents,
    embedding = GigaChatEmbeddings(
    credentials=os.getenv("KEY"), scope="GIGACHAT_API_PERS", verify_ssl_certs=False
    ),
)

def build_open_turrets_tool(RustPlusBot : IRustPlusBot):

	@tool
	async def open_turrets_tool(isOpen : bool):
		'''
		Игровая команда. Вызывай эту функцию если нужно открыть или закрыть турели

		Эта функция возвращает строку-информацию о результате выполнения этой команды 
		(открылись ли турели, закрылись или турелей нету для выполнения этой команды)

		Args:
			isOpen - True если нужно открыть, False если нужно закрыть
		'''
		return await RustPlusBot.open_turrets(isOpen)


	return open_turrets_tool

def build_search_item_tool(RustPlusBot : IRustPlusBot):


	@tool
	async def search_item_tool(item_name : str) -> str:
		'''
		Эта функция возвращает строку-информацию о наличии предмета в различных магазинах (квадратах)

		Args:
			item_name - название предмета для поиска
		'''
		
		doc = vectorstore.similarity_search(item_name, k =1)[0]
		KeyWord = doc.metadata['KeyWord']
		info = await RustPlusBot.search_item(KeyWord)

		return info

		'''
		return "B15"
		'''

	return search_item_tool
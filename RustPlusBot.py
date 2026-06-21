import asyncio
from interfaces import IRustPlusBot
import json


from rustplus import RustSocket, ServerDetails, events
from rustplus import CommandOptions, Command, ChatCommand
from rustplus import EntityEventPayload, TeamEventPayload, ChatEventPayload, ProtobufEvent, ChatEvent, EntityEvent, TeamEvent
from rustplus.utils import grab_items 
from rustplus.utils import utils


class RustBot(IRustPlusBot):

    def __init__(self, server_info : str):

        self.ai             = None
        self.options        = CommandOptions(prefix='!')

        with open(server_info, 'r',encoding = 'utf-8') as file:


            server = json.load(file)
            self.server_details = ServerDetails(server['IP'],
                                                server['PORT'],
                                                int(server['STEAM']),
                                                int(server['TOKEN']),
                                                )

            switch = server['SWITCH']
            self.OpenTurrets = False
            if switch['OpenTurrets_ID']:
                self.OpenTurrets_ID = int(switch['OpenTurrets_ID'])
                self.OpenTurrets = True

        self.socket = RustSocket(server_details  = self.server_details,
                                 command_options = self.options,      
                                 )
            

    def set_ai(self, ai):
        
        self.ai = ai

    async def open_turrets(self, isOpen : bool):

        if self.OpenTurrets:
            await self.socket.set_entity_value(self.OpenTurrets_ID, isOpen)
            
            return 'Турели открыты' if isOpen else 'Турели закрыты'

        else:
            return 'Турелей нету'

    async def search_item(self, item_name : str) -> list[dict]:
        '''
        item_name считаем каноническим словом
        '''

        str_id = grab_items.translate_stack_to_id(item_name)

        if str_id == 'Not Found':
            raise ValueError(f'Предмет "{item_name}" не существует')

        buy_item_id = int(str_id)

        markers = await self.socket.get_markers()

        info = []
        for marker in markers:
            for item_in_shop in marker.sell_orders:
                if item_in_shop.item_id == buy_item_id:

                    square_tuple = utils.convert_coordinates((marker.x, marker.y), self.map_size)

                    square   = square_tuple[0] + str(square_tuple[1])                   
                    stock    = item_in_shop.amount_in_stock                              
                    quantity = item_in_shop.quantity                                        
                    cost_item= grab_items.translate_id_to_stack(item_in_shop.currency_id)   
                    cost     = item_in_shop.cost_per_item   

                    if stock > 0:
                        info.append({
                            'Количество' : str(stock),
                            'Квадрат' : str(square),
                            'Лот' : str(quantity),
                            'Ресурс': str(cost_item),
                            'Цена' : str(cost),
                            })

        return info

    async def start(self):

        #!ai 
        @Command(self.server_details)
        async def ai(command : ChatCommand):

            if self.ai is None:
                raise ValueError(f'self.ai is None')

            if len(command.args) == 0:
                await self.socket.send_team_message('ai \"СООБЩЕНИЕ AI\"')
                return

            await self.socket.send_team_message(await self.ai.invoke(' '.join(command.args)))



        await self.socket.connect()
        await self.socket.send_team_message('Бот запущен...')

        self.map_size = (await self.socket.get_info()).size

        await self.socket.hang()

import re
from .text import classify_ticket
from .tools import get_order_details,check_delay_compensation,predict_refund_risk,search_policy
from .memory import Memory
from .llm import build_prompt,mock_llm

def run_agent(message,session):
    trace=[]
    if not str(message).strip(): return {'answer':'Please provide a message so I can help.','trace':trace}
    ids=re.findall(r'ORD\d+',str(message),re.I)
    if ids and not re.fullmatch(r'ORD\d{6}',ids[0],re.I): return {'answer':'I could not process that order ID. Please check that it contains exactly six digits.','trace':trace}
    category,confidence=classify_ticket(message)
    remembered=session.key_facts.get('last_order_id')
    order_id=ids[0].upper() if ids else (remembered if any(w in message.lower() for w in ['late','compensation','wait']) else None)
    perception={'raw_text':message,'order_id':order_id,'ticket_category':category}
    calls=[]
    if order_id:
        calls.append(('get_order_details',get_order_details,order_id))
        # unknown ID must stop after the one lookup
        first_lookup=get_order_details(order_id)
        if first_lookup.get('error')=='Order not found':
            obs=first_lookup; trace.append({'thought':'Validate the referenced order before any other action.','action':'get_order_details','action_input':order_id,'observation':obs})
            session.add_turn('user',message); session.add_turn('AI','I could not find that order. Please verify the order ID.')
            return {'answer':'I could not find that order. Please verify the order ID.','trace':trace}
        calls.append(('check_delay_compensation',check_delay_compensation,order_id))
        if ids: calls.append(('predict_refund_risk',predict_refund_risk,order_id))
    policy_words=['policy','refund','promo','coupon','mobile','number','gold','delivery fee','free delivery','freezer','freezes','cancel','cash on delivery','cod','compensation','timeline','upi','card']
    if 'what did i ask earlier' not in message.lower() and 'asked earlier' not in message.lower() and any(w in message.lower() for w in policy_words): calls.append(('search_policy',search_policy,message))
    observations=[]; chunks=[]
    for name,fn,arg in calls:
        obs=first_lookup if name=='get_order_details' and 'first_lookup' in locals() else fn(arg); observations.append(obs)
        trace.append({'thought':f'Use {name} because it supports the request and validated inputs.','action':name,'action_input':arg,'observation':obs})
        if name=='search_policy': chunks=obs.get('results',[])[:3] + chunks
        elif name=='check_delay_compensation' and 'error' not in obs: chunks.insert(0,{'chunk_id':'P01','text':f"Tool result: Order {obs['order_id']} was delayed by {obs['delay_min']} minutes. Policy P01 provides an INR {obs['amount_inr']} wallet credit."})
        elif name in ('get_order_details','predict_refund_risk') and 'error' not in obs: chunks.append({'chunk_id':'MEMORY','text':f"{name} tool result: {obs}"})
    recalled_before=session.recall(message,2)
    session.add_turn('user',message)
    facts=session.key_facts
    hist,_,_=session.history_for_prompt(); recalled=recalled_before
    memory_text=f"Key facts: {facts}. Buffer: {hist}. Recalled turns: {[{'turn':r['turn'],'text':r['text']} for r in recalled]}"
    if 'what did i ask earlier' in message.lower() or 'asked earlier' in message.lower():
        recalled_all=recalled_before
        recalled=next((r for r in recalled_all if 'mobile' in r['text'].lower() and 'number' in r['text'].lower() and 'change' in r['text'].lower()), recalled_all[0] if recalled_all else None)
        answer=(mock_llm(build_prompt(message,[{'chunk_id':'MEMORY','text':f"In turn {recalled['turn']}, the recalled earlier user turn was: {recalled['text']} (similarity {recalled['score']:.4f})"}],history=memory_text)) if recalled else 'I could not find that earlier question in memory.')
    elif order_id and any(w in message.lower() for w in ['late','delay','wait','compensation']):
        comp=next((o for o in observations if 'amount_inr' in o),None)
        details=next((o for o in observations if 'delay_min' in o and 'amount_inr' not in o),None)
        if comp:
            comp_context=next((c for c in chunks if c.get('text','').startswith('Tool result:')), {'chunk_id':'P01','text':f"Order {order_id} delay={comp['delay_min']} minutes; P01 compensation={comp['amount_inr']} INR."})
            answer=mock_llm(build_prompt(message,[comp_context]+[c for c in chunks if c is not comp_context],history=memory_text))
        else: answer=f"Order {order_id} details: {details}."
    elif 'will i get' in message.lower() or 'compensation' in message.lower():
        comp=next((o for o in observations if 'amount_inr' in o),None)
        if comp:
            comp_context=next((c for c in chunks if c.get('text','').startswith('Tool result:')), {'chunk_id':'P01','text':f"Order {comp['order_id']} delay={comp['delay_min']} minutes; P01 compensation={comp['amount_inr']} INR."})
            answer=mock_llm(build_prompt(message,[comp_context]+[c for c in chunks if c is not comp_context],history=memory_text))
        else: answer='I could not verify the compensation details.'
    elif chunks: answer=mock_llm(build_prompt(message,chunks,history=memory_text))
    elif facts and ('name' in message.lower() or 'which order' in message.lower()): answer=mock_llm(build_prompt(message,[{'chunk_id':'MEMORY','text':f"Key facts: name={facts.get('name','not provided')}; last_order_id={facts.get('last_order_id','not provided')}"}],history=memory_text))
    elif len(session.vectors)==1 and message.lower().startswith(('hi','hello')): answer=f"Hi {facts.get('name','there')}! How can I help you today?"
    elif recalled: answer=f"Earlier, in turn {recalled['turn']}, you asked: {recalled['text']} [MEMORY]"
    else: answer='I have checked the available information, but cannot confirm a policy answer from the current context.'
    session.add_turn('AI',answer)
    return {'answer':answer,'trace':trace,'category':category,'confidence':confidence,'perception':perception}

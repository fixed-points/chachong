from django import template

from checker.services import get_semantic_status


register = template.Library()


@register.filter
def percentage(value):
    try:
        return '%.2f%%' % (float(value) * 100)
    except (TypeError, ValueError):
        return '0.00%'


@register.filter
def risk_badge(value):
    mapping = {
        'high': 'danger',
        'medium': 'warning',
        'low': 'success',
        'running': 'primary',
        'completed': 'success',
        'failed': 'danger',
        'pending': 'secondary',
        'parsed': 'success',
        'partial': 'warning',
        'failed_parse': 'danger',
    }
    return mapping.get(value, 'secondary')


@register.simple_tag(takes_context=True)
def active_nav(context, *url_names):
    request = context.get('request')
    if not request or not getattr(request, 'resolver_match', None):
        return ''
    current_name = request.resolver_match.url_name
    return 'is-active' if current_name in url_names else ''


@register.simple_tag(takes_context=True)
def semantic_overview(context):
    request = context.get('request')
    if request and getattr(request, 'user', None) and request.user.is_authenticated and request.user.profile.role == 'teacher':
        return get_semantic_status(request.user)
    return get_semantic_status()

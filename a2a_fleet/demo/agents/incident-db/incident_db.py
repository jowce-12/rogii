"""Stand-in for an internal MCP server (an incident database, a Jira MCP server...).

It runs next to the gateway and is never called by users directly: the
`db-helper` agent uses its tools while answering a request.
"""

from datetime import date, timedelta

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


TODAY = date.today()
INCIDENTS = [
    {'id': 'INC-1042', 'days_ago': 2, 'service': 'vpn', 'severity': 'major', 'status': 'resolved',
     'title': 'VPN logins failed for remote staff',
     'summary': 'An expired intermediate certificate on the VPN gateway blocked new sessions for 47 minutes.'},
    {'id': 'INC-1039', 'days_ago': 4, 'service': 'mail', 'severity': 'minor', 'status': 'resolved',
     'title': 'Outbound mail delayed',
     'summary': 'A full spool disk on the relay delayed outbound mail by up to 20 minutes.'},
    {'id': 'INC-1037', 'days_ago': 6, 'service': 'file-sync', 'severity': 'major', 'status': 'monitoring',
     'title': 'File sync client filling local disks',
     'summary': 'Sync client 4.2 retries failed uploads without backoff and writes a log line per retry.'},
    {'id': 'INC-1021', 'days_ago': 19, 'service': 'printing', 'severity': 'minor', 'status': 'resolved',
     'title': 'Floor 3 printers offline',
     'summary': 'A switch port flapped after a firmware update.'},
]  # fmt: skip

server = MCPServer('incident-db', instructions='Incident records of the IT department.')


def _public(incident: dict) -> dict:
    record = {key: value for key, value in incident.items() if key != 'days_ago'}
    record['date'] = (TODAY - timedelta(days=incident['days_ago'])).isoformat()
    return record


@server.tool()
def search_incidents(since_days: int = 7, keyword: str = '') -> list[dict]:
    """Incidents opened in the last `since_days` days, newest first, optionally filtered by a keyword."""
    keyword = keyword.lower()
    found = [
        incident
        for incident in INCIDENTS
        if incident['days_ago'] <= since_days
        and (not keyword or keyword in (incident['title'] + incident['summary'] + incident['service']).lower())
    ]
    return [
        {key: _public(incident)[key] for key in ('id', 'date', 'service', 'severity', 'status', 'title')}
        for incident in sorted(found, key=lambda item: item['days_ago'])
    ]


@server.tool()
def get_incident(incident_id: str) -> dict:
    """The full record of one incident."""
    for incident in INCIDENTS:
        if incident['id'] == incident_id:
            return _public(incident)
    # ToolError's message reaches the caller; other exceptions are reported without details.
    raise ToolError(f'no incident {incident_id}')


if __name__ == '__main__':
    server.run()

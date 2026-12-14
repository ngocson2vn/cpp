import multiprocessing as mp
from multiprocessing.connection import Connection

class Client:
  def __init__(self, name, conn: Connection):
    self.name = name
    self.conn = conn

  def __call__(self):
    self.conn.send(f"Data from {self.name}")


class Server:
  def __init__(self, conn: Connection):
    self.conn: Connection = conn

  def __call__(self):
    while True:
      data = self.conn.recv()
      print(data)
      if data == "EXIT":
        print("Server exits!")
        break


def main():
  send_conn, recv_conn = mp.Pipe()
  server = Server(recv_conn)
  server_proc = mp.Process(target=server)
  server_proc.start()

  N_CLIENTS = 10
  client_procs = [mp.Process(target=Client(f"Client{i}", send_conn)) for i in range(N_CLIENTS)]
  for cp in client_procs:
    cp.start()

  for cp in client_procs:
    cp.join()

  send_conn.send("EXIT")
  server_proc.join()


if __name__ == "__main__":
  mp.set_start_method("spawn")
  main()

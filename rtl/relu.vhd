library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity relu is
  port (
    clk       : in  std_logic;
    rst       : in  std_logic;
    x_relu    : in  signed(31 downto 0);
    relu_en   : in  std_logic;
    neuron_enable : in std_logic;
    y_relu    : out signed(31 downto 0)
    );
end entity;

architecture rtl of relu is
begin
  process(clk)
  begin
    if rising_edge(clk) then
      if rst = '1' then
        y_relu <= (others => '0');
      elsif relu_en = '1' and neuron_enable = '1' then
        if x_relu < 0 then
          y_relu <= (others => '0');
        else
          y_relu <= x_relu;
        end if;
      end if;
    end if;

  end process;
end architecture;
